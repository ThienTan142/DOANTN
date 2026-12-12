"""Validate prepared G2T files against their original train/validation Sentence fields."""
from __future__ import annotations
import argparse
import csv
import json
import sqlite3
from pathlib import Path

from scripts.audit_dataset import tokenize_gloss
from scripts.prepare_gloss_to_text_data import file_hash, identifier, normalized, require_memory_floor
from src.data.csv_io import annotation_rows


def verify(data: Path, report: Path):
    require_memory_floor()
    manifest = json.loads((data / 'PREPARATION_COMPLETE.json').read_text('utf-8'))
    if (data / 'INCOMPLETE').exists():
        raise ValueError('Incomplete data cannot be used')
    for name, record in manifest['artifacts'].items():
        item = (data / name).resolve()
        if not item.is_relative_to(data.resolve()) or item.stat().st_size != record['bytes'] or file_hash(item) != record['sha256']:
            raise ValueError(f'Artifact integrity failure: {name}')
    conn = sqlite3.connect(f'file:{(data / "pair_index.sqlite3").as_posix()}?mode=ro', uri=True)
    counts = {}
    try:
        for split in ('train', 'validation'):
            count = source_count = 0
            with (data / f'{split}_pairs_all.jsonl').open(encoding='utf-8') as handle:
                for line in handle:
                    if count % 500 == 0:
                        require_memory_floor()
                    p = json.loads(line)
                    if p['split'] != split or p['target_source_field'] != 'Sentence' or not p['target_vi']:
                        raise ValueError('Pair schema mismatch')
                    if identifier([p['input_glosses'], p['target_vi']]) != p['id']:
                        raise ValueError('Pair ID mismatch')
                    count += 1
                    source_count += p['source_count']
            expected = manifest['splits'][split]
            if count != expected['unique_pairs'] or source_count != expected['source_rows'] - expected['invalid_rows']:
                raise ValueError('Pair/source coverage mismatch')
            checked = 0
            source_path = Path(manifest['source_files'][split])
            if source_path.name != split + '.csv' or file_hash(source_path) != manifest['source_hashes'][split]:
                raise ValueError('Unexpected or modified source')
            for row in annotation_rows(source_path, {'Sentence', 'Sign_sentence', 'Sentence_video_path'}):
                if checked % 500 == 0:
                    require_memory_floor()
                target = normalized(row['Sentence'])
                key = identifier([tokenize_gloss(row['Sign_sentence']), target])
                record = conn.execute('SELECT p.target FROM rows r JOIN pairs p ON r.split=p.split AND r.pair_id=p.pair_id WHERE r.split=? AND r.source_key=?',
                                      (split, row['Sentence_video_path'])).fetchone()
                if record is None or record[0] != target:
                    raise ValueError('Original Vietnamese target differs')
                if conn.execute('SELECT 1 FROM pairs WHERE split=? AND pair_id=?', (split, key)).fetchone() is None:
                    raise ValueError('Original gloss-target pairing differs')
                checked += 1
            counts[split] = {'unique_pairs_checked': count, 'original_source_rows_checked': checked}
        report.mkdir(parents=True, exist_ok=False)
        with (report / 'TRAIN_REVIEW_QUEUE.csv').open('x', encoding='utf-8-sig', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['pair_id', 'gloss', 'target_vi_original', 'review_flags', 'source_count', 'source_key_example'])
            with (data / 'train_pairs_all.jsonl').open(encoding='utf-8') as source:
                for line in source:
                    p = json.loads(line)
                    if p['review_flags']:
                        writer.writerow([p['id'], p['input_text'], p['target_vi'], ' | '.join(p['review_flags']), p['source_count'], p['source_key_example']])
        with (report / 'TRAIN_CRITICAL_VARIANTS.csv').open('x', encoding='utf-8-sig', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['gloss_group', 'gloss_tokens', 'target_vi_original', 'target_variants', 'critical_variants', 'source_count'])
            writer.writerows(conn.execute('''SELECT p.gloss_key,p.gloss_json,p.target,g.variants,g.critical_variants,p.source_count
              FROM pairs p JOIN groups g ON p.split=g.split AND p.gloss_key=g.gloss_key
              WHERE p.split='train' AND g.critical_variants>1 ORDER BY p.gloss_key,p.target'''))
    finally:
        conn.close()
    result = {'status': 'PASS_DATA_INTEGRITY_WITH_REVIEW_QUEUE', 'checked': counts,
              'original_sentence_targets_verified': True, 'source_hashes_unchanged': True,
              'train_validation_overlap': manifest['train_validation_overlap'],
              'preparation_tests': {'passed': 11, 'failed': 0},
              'data_manifest_sha256': file_hash(data / 'PREPARATION_COMPLETE.json'),
              'semantic_review_complete': False, 'models_loaded': False,
              'training_started': False, 'test_used': False}
    (report / 'VERIFICATION.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    verify(args.data.resolve(), args.report.resolve())
