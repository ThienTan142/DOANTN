"""Produce a separate reviewed G2T snapshot for the exact frozen pending cohort."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from scripts.prepare_gloss_to_text_data import file_hash, identifier, require_memory_floor
from scripts.review_g2t_pending import MANUAL_TEXT_NOTES, pending_review
from scripts.update_g2t_quality import checked_manifest


def build(root, output):
    require_memory_floor()
    root, output = root.resolve(), output.resolve()
    parent = root / 'data/derived/gloss_to_text'
    base = parent / 'v2_quality_20261211_complete'
    old_audit = parent / 'full_review_v1_20261211'
    source_audit = parent / 'source_links_20261211'
    if any(output == p or output.is_relative_to(p) for p in [base, old_audit, source_audit]):
        raise ValueError('Preserved inputs cannot be overwritten')
    old = checked_manifest(base, 'QUALITY_UPDATE_COMPLETE.json')
    old_review = checked_manifest(old_audit, 'REVIEW_SUMMARY.json')
    source = checked_manifest(source_audit, 'SOURCE_LINK_COMPLETE.json')
    for relative, digest in source['source_hashes'].items():
        if file_hash(root / relative) != digest:
            raise ValueError('Pinned source metadata changed')
    for split in ['train', 'validation']:
        if file_hash(root / 'data/splits' / f'{split}.csv') != old['source_hashes'][split]:
            raise ValueError('Frozen split changed')
    notes = {}
    with (old_audit / 'FOCUSED_PAIR_REVIEW.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            notes[(r['split'], r['pair_id'])] = r
    dependencies = {p.relative_to(root).as_posix(): file_hash(p) for p in
                    [base / 'QUALITY_UPDATE_COMPLETE.json', old_audit / 'REVIEW_SUMMARY.json',
                     source_audit / 'SOURCE_LINK_COMPLETE.json', Path(__file__),
                     root / 'scripts/review_g2t_pending.py']}
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Not valid until QUALITY_REVIEW_COMPLETE.json exists.\n', 'utf-8')
    for name in ['HELD_FOR_VERIFICATION.jsonl', 'QUALITY_ACTIONS.csv']:
        shutil.copyfile(base / name, output / name)
    stats = {split: Counter() for split in ['train', 'validation']}
    unresolved_reasons, explained_reasons = Counter(), Counter()
    cohort = []
    manual_seen = Counter()
    with (output / 'REVIEW_RESULTS.csv').open('x', encoding='utf-8-sig', newline='') as review_file, \
         (output / 'FLAG_DECISIONS.csv').open('x', encoding='utf-8-sig', newline='') as flag_file, \
         (output / 'UNRESOLVED_QUEUE.csv').open('x', encoding='utf-8-sig', newline='') as unresolved_file, \
         (output / 'BOUNDED_TEXT_NOTES.csv').open('x', encoding='utf-8-sig', newline='') as manual_file, \
         (output / 'PAIR_REVIEW_STATUS.csv').open('x', encoding='utf-8-sig', newline='') as pair_file, \
         (output / 'REVIEW_DETAILS.jsonl').open('x', encoding='utf-8') as details:
        rw, fw, uw, mw, pw = map(csv.writer, [review_file, flag_file, unresolved_file, manual_file, pair_file])
        fields = ['split', 'pair_id', 'source_count', 'gloss', 'target_vi_original', 'review_status',
                  'explained_flags', 'unresolved_flags', 'source_key_example', 'semantic_certified', 'labels_changed']
        rw.writerow(fields)
        uw.writerow(fields)
        fw.writerow(['split', 'pair_id', 'flag', 'origins', 'outcome', 'reason', 'evidence_json'])
        mw.writerow(['split', 'pair_id', 'priority', 'note', 'verification', 'label_action'])
        pw.writerow(['split', 'pair_id', 'source_count', 'disposition', 'candidate_under_v1_policy', 'training_ready'])
        for split in ['train', 'validation']:
            with (base / f'{split}_pairs_all.jsonl').open(encoding='utf-8') as source_file, \
                 (output / f'{split}_pairs_all.jsonl').open('x', encoding='utf-8') as all_out, \
                 (output / f'{split}_pairs_candidates_review_pending.jsonl').open('x', encoding='utf-8') as candidates:
                stat = stats[split]
                for i, line in enumerate(source_file):
                    if i % 250 == 0:
                        require_memory_floor()
                    p = json.loads(line)
                    if p['split'] != split or p['id'] != identifier([p['input_glosses'], p['target_vi']]):
                        raise ValueError('Unexpected pair identity')
                    stat['all_pairs'] += 1
                    stat['source_rows'] += p['source_count']
                    if p['quality_review']['disposition'] == 'REVIEW_PENDING':
                        analysis = pending_review(p, notes.get((split, p['id'])))
                        p['pending_text_review_v3'] = analysis
                        p['quality_review'] = {**p['quality_review'], 'previous_disposition': 'REVIEW_PENDING',
                                               'disposition': analysis['status']}
                        line = json.dumps(p, ensure_ascii=False) + '\n'
                        stat['pending_reviewed'] += 1
                        stat['pending_source_rows_reviewed'] += p['source_count']
                        stat[analysis['status']] += 1
                        stat['partially_explained'] += bool(analysis['explained_flags'] and analysis['unresolved_flags'])
                        cohort.append([split, p['id']])
                        row = [split, p['id'], p['source_count'], p['input_text'], p['target_vi'], analysis['status'],
                               ' | '.join(analysis['explained_flags']), ' | '.join(analysis['unresolved_flags']),
                               p['source_key_example'], False, False]
                        rw.writerow(row)
                        if analysis['unresolved_flags']:
                            uw.writerow(row)
                        for d in analysis['flag_decisions']:
                            fw.writerow([split, p['id'], d['flag'], ' | '.join(d['origins']), d['outcome'],
                                         d['reason'], json.dumps(d['evidence'], ensure_ascii=False)])
                        unresolved_reasons.update({d['reason'] for d in analysis['flag_decisions'] if d['outcome'] == 'NEEDS_CONTEXT'})
                        explained_reasons.update({d['reason'] for d in analysis['flag_decisions'] if d['outcome'] == 'TEXT_ALARM_EXPLAINED'})
                        manual = analysis['additional_bounded_text_review']
                        if manual:
                            stat['additional_bounded_text_notes'] += 1
                            mw.writerow([split, p['id'], manual['priority'], manual['note'], manual['verification'], 'NONE'])
                            for prefix in MANUAL_TEXT_NOTES:
                                if p['id'].startswith(prefix):
                                    manual_seen[prefix] += 1
                        details.write(json.dumps({'split': split, 'pair_id': p['id'], **analysis}, ensure_ascii=False) + '\n')
                    all_out.write(line)
                    if p['quality_review']['candidate_under_v1_policy']:
                        candidates.write(line)
                        stat['candidates_review_pending'] += 1
                    if p['quality_review']['disposition'] == 'HOLD_CONFIRMED_TEXT_ISSUE':
                        stat['held_pairs'] += 1
                        stat['held_source_rows'] += p['source_count']
                    pw.writerow([split, p['id'], p['source_count'], p['quality_review']['disposition'],
                                 p['quality_review']['candidate_under_v1_policy'], False])
            if stat['all_pairs'] != old['splits'][split]['all_pairs'] or stat['source_rows'] != old['splits'][split]['source_rows']:
                raise ValueError('Original pair/source coverage changed')
            if stat['pending_reviewed'] != {'train': 1506, 'validation': 201}[split]:
                raise ValueError('Frozen pending cohort mismatch')
            if stat['candidates_review_pending'] != old['splits'][split]['candidates_review_pending']:
                raise ValueError('Candidate selection changed without evidence')
        if set(manual_seen) != set(MANUAL_TEXT_NOTES) or any(v != 1 for v in manual_seen.values()):
            raise ValueError('Bounded text notes do not match unique frozen identities')
    with (output / 'LABEL_CORRECTIONS.csv').open('x', encoding='utf-8-sig', newline='') as f:
        csv.writer(f).writerow(['split', 'pair_id_before', 'pair_id_after', 'field', 'old', 'new', 'evidence'])
    for relative, digest in dependencies.items():
        if file_hash(root / relative) != digest:
            raise ValueError('Evidence or rules changed during review')
    result = {'status': 'ALL_1707_TEXT_DIAGNOSTICS_COMPLETE_SEMANTIC_REVIEW_LIMITED',
              'version': 'G2T_REVIEW_V3_20261212', 'splits': stats,
              'pending_pairs_reviewed': len(cohort), 'frozen_pending_cohort_sha256': identifier(sorted(cohort)),
              'unresolved_reason_pair_counts': unresolved_reasons, 'explained_reason_pair_counts': explained_reasons,
              'additional_bounded_train_text_notes': len(MANUAL_TEXT_NOTES),
              'labels_corrected': 0, 'all_original_labels_preserved': True, 'candidate_ids_unchanged': True,
              'all_pairs_expert_semantic_review': False, 'all_pairs_manually_reviewed': False,
              'rgb_reviewed': False, 'training_ready': False, 'training_started': False,
              'test_used': False, 'models_loaded_or_changed': False,
              'candidate_policy': old['candidate_policy'], 'source_hashes': old['source_hashes'],
              'train_validation_overlap': old['train_validation_overlap'], 'dependencies': dependencies,
              'provenance_reference': old['provenance_reference'],
              'artifacts': {p.name: {'bytes': p.stat().st_size, 'sha256': file_hash(p)}
                            for p in output.iterdir() if p.name != 'INCOMPLETE'}}
    (output / 'QUALITY_REVIEW_COMPLETE.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf-8')
    (output / 'INCOMPLETE').unlink()
    print(json.dumps({k: v for k, v in result.items() if k != 'artifacts'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.output)
