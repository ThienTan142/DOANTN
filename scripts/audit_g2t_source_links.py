"""Reconcile selected train/validation metadata by source identity, never by row order."""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

from scripts.audit_dataset import tokenize_gloss
from scripts.prepare_gloss_to_text_data import file_hash, normalized, require_memory_floor
from src.data.csv_io import annotation_rows

ANCHORS = ('Sentence_video_path', 'ID_video', 'ID_sentence', 'group', 'view', 'scene', 'video_belong_id')
REQUIRED = set(ANCHORS) | {'Sentence', 'Sign_sentence', 'Category'}


def classify_source_link(local, originals):
    result = {'status': 'MISSING_SOURCE', 'replacement_target': None}
    if not originals:
        return result
    if any(any(normalized(row.get(k, '')) != normalized(local.get(k, '')) for k in ANCHORS) for row in originals):
        return {**result, 'status': 'ANCHOR_CONFLICT'}
    try:
        gloss = tokenize_gloss(local['Sign_sentence'])
        if any(tokenize_gloss(row['Sign_sentence']) != gloss for row in originals):
            return {**result, 'status': 'GLOSS_CONFLICT'}
    except ValueError:
        return {**result, 'status': 'GLOSS_CONFLICT'}
    targets = {normalized(row['Sentence']) for row in originals}
    if len(targets) != 1:
        return {**result, 'status': 'SOURCE_AMBIGUITY'}
    target = next(iter(targets))
    if not target or '\ufffd' in target:
        return {**result, 'status': 'INVALID_SOURCE_TARGET'}
    if normalized(local['Sentence']) == target:
        return {**result, 'status': 'MATCH'}
    return {'status': 'SOURCE_TARGET_RESTORE_CANDIDATE', 'replacement_target': target}


def audit(root, output):
    require_memory_floor()
    root, output = root.resolve(), output.resolve()
    preparation = root / 'data/derived/gloss_to_text/v1_20261211_complete/PREPARATION_COMPLETE.json'
    prepared = json.loads(preparation.read_text('utf-8'))
    source_lock = json.loads((root / 'configs/source_manifest.json').read_text('utf-8'))
    locked = {row['path']: row['sha256'] for row in source_lock['files']}
    names = ['Dataset_full_lab.csv', 'Dataset_full_real.csv', 'Vocabulary_full_lab.csv', 'Vocabulary_full_real.csv']
    source_paths = [root / 'data/raw/labels' / name for name in names]
    hashes = {}
    for p in source_paths:
        rel = p.relative_to(root).as_posix()
        hashes[rel] = file_hash(p)
        if hashes[rel] != locked[rel]:
            raise ValueError(f'Pinned original metadata differs: {rel}')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Incomplete source-link audit; do not apply patches.\n', 'utf-8')
    conn = sqlite3.connect(output / 'selected_source_index.sqlite3')
    conn.execute('PRAGMA cache_size=-1024')
    conn.executescript('''
      CREATE TABLE selected(split TEXT,source_key TEXT PRIMARY KEY,sentence_id TEXT,row_json TEXT);
      CREATE INDEX selected_sentence ON selected(sentence_id);
      CREATE TABLE originals(source_key TEXT,source_file TEXT,record_number INTEGER,row_json TEXT);
      CREATE INDEX originals_key ON originals(source_key);
      CREATE TABLE vocabulary(sentence_id TEXT,source_file TEXT,record_number INTEGER,row_json TEXT);
      CREATE INDEX vocabulary_id ON vocabulary(sentence_id);
    ''')
    counts = {'selected_rows': Counter(), 'source_matches': Counter(), 'selected_vocabulary_records': Counter(),
              'link_status': {}, 'dictionary_status': {}, 'eligible_target_restores': 0}
    try:
        for split in ('train', 'validation'):
            p = root / 'data/splits' / f'{split}.csv'
            if file_hash(p) != prepared['source_hashes'][split]:
                raise ValueError(f'Frozen source split changed: {split}')
            for i, row in enumerate(annotation_rows(p, REQUIRED)):
                if i % 500 == 0:
                    require_memory_floor()
                conn.execute('INSERT INTO selected VALUES(?,?,?,?)',
                             (split, row['Sentence_video_path'], row['ID_sentence'], json.dumps(row, ensure_ascii=False)))
                counts['selected_rows'][split] += 1
        conn.commit()
        for p in source_paths:
            is_vocabulary = p.name.startswith('Vocabulary')
            selector = 'ID_sentence' if is_vocabulary else 'Sentence_video_path'
            for i, row in enumerate(annotation_rows(p, {selector, 'Sentence', 'Sign_sentence'}), 1):
                if i % 500 == 1:
                    require_memory_floor()
                # Inspect annotations only after selecting a known train/validation identity.
                field = 'sentence_id' if is_vocabulary else 'source_key'
                if conn.execute(f'SELECT 1 FROM selected WHERE {field}=? LIMIT 1', (row[selector],)).fetchone() is None:
                    continue
                if is_vocabulary:
                    conn.execute('INSERT INTO vocabulary VALUES(?,?,?,?)',
                                 (row[selector], p.name, i, json.dumps(row, ensure_ascii=False)))
                    counts['selected_vocabulary_records'][p.name] += 1
                else:
                    conn.execute('INSERT INTO originals VALUES(?,?,?,?)',
                                 (row[selector], p.name, i, json.dumps(row, ensure_ascii=False)))
                    counts['source_matches'][p.name] += 1
            conn.commit()
        with (output / 'SOURCE_LINK_AUDIT.csv').open('x', encoding='utf-8-sig', newline='') as f, \
             (output / 'REPAIR_CANDIDATES.jsonl').open('x', encoding='utf-8') as candidates:
            writer = csv.writer(f)
            writer.writerow(['split', 'source_key', 'sentence_id', 'source_link_status', 'dictionary_status',
                             'eligible_target_restore', 'current_sentence', 'source_sentence', 'source_files', 'source_record_numbers'])
            for i, (split, key, sentence_id, local_json) in enumerate(conn.execute('SELECT * FROM selected ORDER BY split,source_key')):
                if i % 500 == 0:
                    require_memory_floor()
                local = json.loads(local_json)
                raw = list(conn.execute('SELECT source_file,record_number,row_json FROM originals WHERE source_key=?', (key,)))
                originals = [json.loads(x[2]) for x in raw]
                result = classify_source_link(local, originals)
                vocab = [json.loads(x[0]) for x in conn.execute('SELECT row_json FROM vocabulary WHERE sentence_id=?', (sentence_id,))]
                target = result['replacement_target'] or normalized(local['Sentence'])
                agrees = bool(vocab) and all(normalized(v['Sentence']) == target and
                           tokenize_gloss(v['Sign_sentence']) == tokenize_gloss(local['Sign_sentence']) for v in vocab)
                dictionary = 'MATCH' if agrees else 'DICTIONARY_DISAGREEMENT' if vocab else 'NOT_IN_DICTIONARY'
                eligible = result['status'] == 'SOURCE_TARGET_RESTORE_CANDIDATE' and agrees
                counts['link_status'].setdefault(split, Counter())[result['status']] += 1
                counts['dictionary_status'].setdefault(split, Counter())[dictionary] += 1
                counts['eligible_target_restores'] += eligible
                writer.writerow([split, key, sentence_id, result['status'], dictionary, eligible,
                                 local['Sentence'], ' || '.join(dict.fromkeys(x['Sentence'] for x in originals)),
                                 ' | '.join(x[0] for x in raw), ' | '.join(str(x[1]) for x in raw)])
                if result['status'] != 'MATCH' or dictionary != 'MATCH':
                    candidates.write(json.dumps({'split': split, 'source_key': key, 'local': local,
                        'originals': originals, 'dictionary_references': vocab, **result,
                        'eligible_target_restore': eligible}, ensure_ascii=False) + '\n')
    finally:
        conn.close()
    for p in source_paths:
        if file_hash(p) != hashes[p.relative_to(root).as_posix()]:
            raise ValueError('Original source changed while auditing')
    for split in ('train', 'validation'):
        if file_hash(root / 'data/splits' / f'{split}.csv') != prepared['source_hashes'][split]:
            raise ValueError('Frozen split changed while auditing')
    result = {'status': 'SOURCE_LINK_AUDIT_COMPLETE', 'counts': counts,
              'source_repo': source_lock['repo'], 'source_revision': source_lock['revision'],
              'source_hashes': hashes, 'original_files_unchanged': True,
              'only_allowlisted_train_validation_annotations_analyzed': True,
              'test_file_opened': False, 'test_annotations_used': False, 'labels_changed': False,
              'models_loaded': False, 'training': False,
              'script_sha256': file_hash(Path(__file__)),
              'artifacts': {p.name: {'bytes': p.stat().st_size, 'sha256': file_hash(p)}
                            for p in output.iterdir() if p.name != 'INCOMPLETE'}}
    (output / 'SOURCE_LINK_COMPLETE.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf-8')
    (output / 'INCOMPLETE').unlink()
    print(json.dumps({k: v for k, v in result.items() if k != 'artifacts'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.output)
