"""Prepare original Sentence targets for a separate G2T module; metadata only.

Only train.csv and validation.csv are read. No split is reassigned, no labels are
reconstructed, and no model/tokenizer/checkpoint or test data is loaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import unicodedata
from collections import Counter
from pathlib import Path

from scripts.audit_dataset import tokenize_gloss
from src.data.csv_io import annotation_rows

REQUIRED = {'Sentence_video_path', 'ID_video', 'ID_sentence', 'group', 'view',
            'scene', 'video_belong_id', 'Sentence', 'Sign_sentence', 'Category'}
NEGATIVES = {'không', 'chưa', 'đừng', 'chẳng', 'chớ'}
MODALS = {'nên', 'muốn', 'cần', 'phải'}
QUESTION_WORDS = {'gì', 'ai', 'đâu', 'sao', 'mấy', 'nào'}


def normalized(value):
    return ' '.join(unicodedata.normalize('NFC', value).split())


def canon(value):
    return normalized(value).casefold()


def serialized(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def identifier(value):
    return hashlib.sha256(serialized(value).encode('utf-8')).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def marker_signature(text):
    words = set(re.findall(r'[^\W_]+', canon(text), re.UNICODE))
    modal = words & MODALS
    if 'có thể' in canon(text):
        modal.add('có thể')
    return words & NEGATIVES, modal, text.rstrip().endswith('?')


def text_flags(glosses, target):
    source = ' '.join(glosses)
    sn, sm, _ = marker_signature(source)
    tn, tm, tq = marker_signature(target)
    flags = []
    if sn != tn:
        flags.append('negative_marker_gap')
    if sm != tm:
        flags.append('modality_marker_gap')
    source_words = set(re.findall(r'[^\W_]+', canon(source), re.UNICODE))
    if tq and '?' not in source and not (source_words & QUESTION_WORDS):
        flags.append('question_cue_gap')
    return flags


def prepare_pairs(train_csv: Path, validation_csv: Path, output: Path, guard=None):
    inputs = {'train': Path(train_csv).resolve(), 'validation': Path(validation_csv).resolve()}
    if any(path.stem.casefold() != split for split, path in inputs.items()):
        raise ValueError('Only explicit train.csv / validation.csv metadata inputs are allowed')
    output = Path(output).resolve()
    if guard:
        guard()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Not ready until PREPARATION_COMPLETE.json exists.\n', 'utf-8')
    before = {split: file_hash(path) for split, path in inputs.items()}
    conn = sqlite3.connect(output / 'pair_index.sqlite3')
    conn.execute('PRAGMA cache_size=-1024')
    conn.execute('PRAGMA temp_store=FILE')
    conn.executescript('''
    CREATE TABLE rows(split TEXT, source_key TEXT, sentence_id TEXT, recording TEXT,
                      gloss_key TEXT, target_key TEXT, pair_id TEXT, PRIMARY KEY(split,source_key));
    CREATE TABLE pairs(split TEXT,pair_id TEXT,gloss_key TEXT,target_key TEXT,critical_key TEXT,
                       gloss_json TEXT,target TEXT,flags TEXT,source_count INTEGER,first_source TEXT,
                       PRIMARY KEY(split,pair_id));
    CREATE INDEX pair_gloss ON pairs(split,gloss_key);
    ''')
    stats = {split: {'source_rows': 0, 'invalid_rows': 0} for split in inputs}
    try:
        with (output / 'rejected_rows.csv').open('x', encoding='utf-8-sig', newline='') as handle:
            rejected = csv.writer(handle)
            rejected.writerow(['split', 'row', 'source_key', 'reason'])
            for split, path in inputs.items():
                for number, row in enumerate(annotation_rows(path, REQUIRED), 1):
                    if guard and number % 500 == 1:
                        guard()
                    stats[split]['source_rows'] += 1
                    try:
                        glosses = tokenize_gloss(row['Sign_sentence'])
                        target = normalized(row['Sentence'])
                        if not target:
                            raise ValueError('empty Sentence target')
                        if any('\ufffd' in text or any(ord(c) < 32 and c not in '\r\n\t' for c in text)
                               for text in [*glosses, target]):
                            raise ValueError('replacement character or control character')
                    except ValueError as exc:
                        stats[split]['invalid_rows'] += 1
                        rejected.writerow([split, number, row['Sentence_video_path'], str(exc)])
                        continue
                    pair_id = identifier([glosses, target])
                    gloss_key = identifier([canon(g) for g in glosses])
                    target_key = identifier(canon(target))
                    negative, modal, question = marker_signature(target)
                    critical_key = identifier([sorted(negative), sorted(modal), question])
                    recording = serialized([row['scene'], row['group'], row['ID_video'], row['video_belong_id']])
                    try:
                        conn.execute('INSERT INTO rows VALUES(?,?,?,?,?,?,?)',
                                     (split, row['Sentence_video_path'], row['ID_sentence'], recording,
                                      gloss_key, target_key, pair_id))
                    except sqlite3.IntegrityError as exc:
                        raise ValueError('duplicate source key in split') from exc
                    conn.execute('''INSERT INTO pairs VALUES(?,?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(split,pair_id) DO UPDATE SET source_count=source_count+1''',
                        (split, pair_id, gloss_key, target_key, critical_key, serialized(glosses), target,
                         serialized(text_flags(glosses, target)), 1, row['Sentence_video_path']))
                conn.commit()
        conn.executescript('''
        CREATE TABLE groups AS SELECT split,gloss_key,COUNT(DISTINCT target_key) variants,
            COUNT(DISTINCT critical_key) critical_variants FROM pairs GROUP BY split,gloss_key;
        CREATE UNIQUE INDEX group_key ON groups(split,gloss_key);
        ''')
        overlap = {}
        for name, field in [('source_key', 'source_key'), ('sentence_id', 'sentence_id'),
                            ('recording', 'recording'), ('canonical_gloss', 'gloss_key'),
                            ('canonical_target', 'target_key')]:
            overlap[name] = conn.execute(f'''SELECT COUNT(*) FROM
                (SELECT DISTINCT {field} FROM rows WHERE split='train'
                 INTERSECT SELECT DISTINCT {field} FROM rows WHERE split='validation')''').fetchone()[0]
        for split in inputs:
            counts = Counter()
            with (output / f'{split}_pairs_all.jsonl').open('x', encoding='utf-8') as all_out, \
                 (output / f'{split}_pairs_candidate_clean.jsonl').open('x', encoding='utf-8') as clean_out:
                query = '''SELECT p.pair_id,p.gloss_json,p.target,p.flags,p.source_count,p.first_source,
                           g.variants,g.critical_variants FROM pairs p JOIN groups g
                           ON p.split=g.split AND p.gloss_key=g.gloss_key
                           WHERE p.split=? ORDER BY p.pair_id'''
                for index, (pair_id, gloss_json, target, flags_json, source_count, first, variants, critical) in enumerate(conn.execute(query, (split,))):
                    if guard and index % 500 == 0:
                        guard()
                    flags = json.loads(flags_json)
                    if critical > 1:
                        flags.append('critical_target_variant')
                    glosses = json.loads(gloss_json)
                    item = {'id': pair_id, 'split': split, 'input_glosses': glosses,
                            'input_text': ' | '.join(glosses), 'target_vi': target,
                            'target_source_field': 'Sentence', 'source_count': source_count,
                            'source_key_example': first, 'target_variants_for_input': variants,
                            'review_flags': flags}
                    line = json.dumps(item, ensure_ascii=False) + '\n'
                    all_out.write(line)
                    counts['unique_pairs'] += 1
                    for flag in flags:
                        counts[flag] += 1
                    if not flags:
                        clean_out.write(line)
                        counts['candidate_clean_pairs'] += 1
                    else:
                        counts['review_pairs'] += 1
            stats[split].update(counts)
            for key in ('unique_pairs', 'candidate_clean_pairs', 'review_pairs'):
                stats[split].setdefault(key, 0)
            stats[split]['canonical_gloss_groups'] = conn.execute(
                'SELECT COUNT(*) FROM groups WHERE split=?', (split,)).fetchone()[0]
            stats[split]['multi_reference_groups'] = conn.execute(
                'SELECT COUNT(*) FROM groups WHERE split=? AND variants>1', (split,)).fetchone()[0]
            stats[split]['critical_variant_groups'] = conn.execute(
                'SELECT COUNT(*) FROM groups WHERE split=? AND critical_variants>1', (split,)).fetchone()[0]
        with (output / 'source_provenance.csv').open('x', encoding='utf-8-sig', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['split', 'source_key', 'sentence_id', 'recording', 'pair_id'])
            writer.writerows(conn.execute('SELECT split,source_key,sentence_id,recording,pair_id FROM rows ORDER BY split,source_key'))
        conn.commit()
    finally:
        conn.close()
    after = {split: file_hash(path) for split, path in inputs.items()}
    if before != after:
        raise ValueError('Source CSV changed during preparation')
    blocked = any(overlap.values()) or any(s['invalid_rows'] for s in stats.values()) or not stats['train'].get('unique_pairs')
    status = 'REQUIRES_REVIEW_BEFORE_TRAINING' if blocked else 'PREPARED_WITH_REVIEW_QUEUE' if any(s.get('review_pairs', 0) for s in stats.values()) else 'PREPARED'
    result = {'status': status, 'splits': stats, 'train_validation_overlap': overlap,
              'source_hashes': before, 'source_files': {s: str(p) for s, p in inputs.items()},
              'normalization': 'NFC + target whitespace; keep original gloss token boundaries/case/punctuation',
              'review_flags_are_heuristics_not_proven_annotation_errors': True,
              'training_candidates_are_not_expert_semantic_certification': True,
              'split_reassigned': False, 'test_used': False, 'models_loaded': False,
              'training_started': False}
    artifacts = {p.name: {'bytes': p.stat().st_size, 'sha256': file_hash(p)}
                 for p in output.iterdir() if p.name != 'INCOMPLETE'}
    result['artifacts'] = artifacts
    temporary = output / 'completion.tmp'
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf-8')
    os.replace(temporary, output / 'PREPARATION_COMPLETE.json')
    (output / 'INCOMPLETE').unlink()
    return result


def require_memory_floor(mib=512):
    import sys
    if sys.platform == 'win32':
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                        *[(name, ctypes.c_ulonglong) for name in
                          ['total_phys', 'available_phys', 'total_page', 'available_page',
                           'total_virtual', 'available_virtual', 'extended']]]
        state = MemoryStatus()
        state.length = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise OSError('Cannot inspect available RAM')
        available = state.available_phys / 2**20
    else:
        values = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        available = int(values['MemAvailable'].split()[0]) / 1024
    if available < mib:
        raise MemoryError(f'RAM guard: {available:.1f} MiB below {mib} MiB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.root / 'data/derived/gloss_to_text/v1_20261211'
    result = prepare_pairs(args.root / 'data/splits/train.csv',
                           args.root / 'data/splits/validation.csv', output,
                           guard=require_memory_floor)
    print(json.dumps({k: v for k, v in result.items() if k != 'artifacts'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
