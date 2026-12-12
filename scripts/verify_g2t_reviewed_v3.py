"""Independently verify coverage, immutable labels, candidate IDs and review ledgers."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from scripts.prepare_gloss_to_text_data import file_hash, identifier, require_memory_floor
from scripts.update_g2t_quality import checked_manifest


def verify(root, output, report):
    require_memory_floor()
    root, output, report = root.resolve(), output.resolve(), report.resolve()
    base = root / 'data/derived/gloss_to_text/v2_quality_20261211_complete'
    old = checked_manifest(base, 'QUALITY_UPDATE_COMPLETE.json')
    new = checked_manifest(output, 'QUALITY_REVIEW_COMPLETE.json')
    source = json.loads((root / 'data/derived/gloss_to_text/source_links_20261211/SOURCE_LINK_COMPLETE.json').read_text('utf-8'))
    for relative, digest in source['source_hashes'].items():
        assert file_hash(root / relative) == digest, 'Original source changed'
    for relative, digest in new['dependencies'].items():
        assert file_hash(root / relative) == digest, 'Dependency changed'
    expected_cohort, actual_cohort = set(), set()
    expected_texts = {}
    checks = {}
    counts = Counter()
    for split in ['train', 'validation']:
        assert file_hash(root / 'data/splits' / f'{split}.csv') == old['source_hashes'][split]
        pairs = source_rows = 0
        with (base / f'{split}_pairs_all.jsonl').open('rb') as a, \
             (output / f'{split}_pairs_all.jsonl').open('rb') as b:
            for old_line, new_line in zip_longest(a, b):
                if pairs % 250 == 0:
                    require_memory_floor()
                assert old_line is not None and new_line is not None
                p, q = json.loads(old_line), json.loads(new_line)
                assert all(q[k] == value for k, value in p.items() if k != 'quality_review'), 'Original pair fields changed'
                assert q['id'] == identifier([q['input_glosses'], q['target_vi']])
                pairs += 1
                source_rows += p['source_count']
                if p['quality_review']['disposition'] == 'REVIEW_PENDING':
                    identity = (split, p['id'])
                    expected_cohort.add(identity)
                    expected_texts[identity] = (p['input_text'], p['target_vi'], str(p['source_count']))
                    assert set(q) == set(p) | {'pending_text_review_v3'}
                    analysis = q['pending_text_review_v3']
                    assert analysis['labels_changed'] is False and analysis['semantic_certified'] is False
                    assert q['quality_review'] == {**p['quality_review'], 'previous_disposition': 'REVIEW_PENDING',
                                                    'disposition': analysis['status']}
                    all_flags = {x['flag'] for x in analysis['flag_decisions']}
                    assert len(all_flags) == len(analysis['flag_decisions'])
                    assert set(analysis['explained_flags']).isdisjoint(analysis['unresolved_flags'])
                    assert all_flags == set(analysis['explained_flags']) | set(analysis['unresolved_flags'])
                    assert set(p['review_flags']) | set(p['full_review']['flags']) <= all_flags
                    counts[analysis['status']] += 1
                else:
                    assert old_line == new_line, 'Non-cohort record changed'
        before_ids, after_ids = [], []
        for directory, ids in [(base, before_ids), (output, after_ids)]:
            with (directory / f'{split}_pairs_candidates_review_pending.jsonl').open(encoding='utf-8') as f:
                for line in f:
                    p = json.loads(line)
                    assert p['id'] == identifier([p['input_glosses'], p['target_vi']])
                    assert p['quality_review']['candidate_under_v1_policy'] is True
                    ids.append(p['id'])
        assert before_ids == after_ids, 'Candidate IDs/order changed'
        checks[split] = {'original_pairs_unchanged': pairs, 'source_rows_unchanged': source_rows,
                         'candidate_ids_and_order_unchanged': len(after_ids)}
    assert len(expected_cohort) == 1707
    csv_counts = {}
    for name in ['REVIEW_RESULTS.csv', 'UNRESOLVED_QUEUE.csv', 'LABEL_CORRECTIONS.csv', 'BOUNDED_TEXT_NOTES.csv', 'PAIR_REVIEW_STATUS.csv']:
        with (output / name).open('rb') as f:
            assert f.read(3) == b'\xef\xbb\xbf'
        n = 0
        with (output / name).open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                n += 1
                if name == 'REVIEW_RESULTS.csv':
                    key = (row['split'], row['pair_id'])
                    assert key not in actual_cohort
                    actual_cohort.add(key)
                    assert (row['gloss'], row['target_vi_original'], row['source_count']) == expected_texts[key]
                    assert row['labels_changed'] == 'False' and row['semantic_certified'] == 'False'
        csv_counts[name] = n
    assert actual_cohort == expected_cohort
    assert new['frozen_pending_cohort_sha256'] == identifier(sorted([list(k) for k in expected_cohort]))
    assert csv_counts['UNRESOLVED_QUEUE.csv'] == counts['TEXT_REVIEWED_SIGN_CONTEXT_REQUIRED']
    assert csv_counts['LABEL_CORRECTIONS.csv'] == 0 and csv_counts['PAIR_REVIEW_STATUS.csv'] == 10718
    assert csv_counts['BOUNDED_TEXT_NOTES.csv'] == 28
    for name in ['HELD_FOR_VERIFICATION.jsonl', 'QUALITY_ACTIONS.csv']:
        assert file_hash(base / name) == file_hash(output / name), 'Existing hold actions changed'
    result = {'status': 'PASS_FROZEN_1707_REVIEW_AND_IMMUTABLE_LABELS', 'checks': checks,
              'cohort_pairs_verified': len(actual_cohort), 'review_status_counts': counts,
              'csv_rows': csv_counts, 'all_original_fields_preserved': True,
              'non_cohort_records_byte_identical': True, 'original_sources_unchanged': True,
              'candidate_ids_and_order_unchanged': True, 'existing_two_holds_preserved': True,
              'labels_corrected': 0, 'test_used': False, 'models_loaded': False, 'training': False,
              'all_pairs_expert_semantic_review': False,
              'quality_manifest_sha256': file_hash(output / 'QUALITY_REVIEW_COMPLETE.json')}
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    verify(args.root, args.data, args.report)
