"""Version G2T quality decisions without guessing transcripts or editing source labels."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from scripts.prepare_gloss_to_text_data import file_hash, identifier, require_memory_floor

CONFIRMED_TEXT_ISSUES = {'CONFIRMED_TEXT_PAIR_MISMATCH', 'CONFIRMED_TARGET_FACT_ERROR'}


def review_decision(pair, note):
    if note and (note['pair_id'] != pair['id'] or note['split'] != pair['split']):
        raise ValueError('Review evidence belongs to another pair or split')
    held = bool(note and note['text_review_status'] in CONFIRMED_TEXT_ISSUES)
    automatic = pair['full_review']
    pending = bool(pair['review_flags'] or automatic['flags'] or automatic['structural_flags'] or
                   pair['target_variants_for_input'] > 1)
    disposition = 'HOLD_CONFIRMED_TEXT_ISSUE' if held else 'REVIEW_PENDING' if pending else 'NO_AUTOMATED_FLAGS_NOT_CERTIFIED'
    return {'disposition': disposition,
            'candidate_under_v1_policy': not pair['review_flags'] and not held,
            'training_ready': False,
            'text_review_status': note['text_review_status'] if note else 'NOT_MANUALLY_REVIEWED',
            'note': note.get('evidence_note', '') if note else '',
            'source_link': 'MATCH_PINNED_ORIGINAL_METADATA_AND_VOCABULARY',
            'labels_changed': False}


def checked_manifest(directory, name):
    manifest = json.loads((directory / name).read_text('utf-8'))
    if (directory / 'INCOMPLETE').exists():
        raise ValueError(f'Incomplete input: {directory}')
    for filename, record in manifest['artifacts'].items():
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory.resolve()) or file_hash(path) != record['sha256']:
            raise ValueError(f'Input artifact changed: {filename}')
    return manifest


def build(root, output):
    require_memory_floor()
    root, output = root.resolve(), output.resolve()
    parent = root / 'data/derived/gloss_to_text'
    base, audit, source = (parent / name for name in
                          ['v1_20261211_complete', 'full_review_v1_20261211', 'source_links_20261211'])
    if any(output == p or output.is_relative_to(p) for p in [base, audit, source]):
        raise ValueError('Output must be separate from all preserved inputs')
    prepared = checked_manifest(base, 'PREPARATION_COMPLETE.json')
    automatic = checked_manifest(audit, 'AUDIT_COMPLETE.json')
    reviewed = checked_manifest(audit, 'REVIEW_SUMMARY.json')
    links = checked_manifest(source, 'SOURCE_LINK_COMPLETE.json')
    if links['counts']['eligible_target_restores'] or any(set(v) != {'MATCH'} for v in links['counts']['link_status'].values()):
        raise ValueError('Source differences need explicit evidence adjudication before updating candidates')
    for split in ['train', 'validation']:
        if file_hash(root / 'data/splits' / f'{split}.csv') != prepared['source_hashes'][split]:
            raise ValueError('Frozen split differs')
    notes = {}
    with (audit / 'FOCUSED_PAIR_REVIEW.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            key = (row['split'], row['pair_id'])
            if key in notes:
                raise ValueError('Duplicate review identity')
            notes[key] = row
    dependencies = {str(p.relative_to(root).as_posix()): file_hash(p) for p in
                    [base / 'PREPARATION_COMPLETE.json', audit / 'AUDIT_COMPLETE.json',
                     audit / 'REVIEW_SUMMARY.json', source / 'SOURCE_LINK_COMPLETE.json']}
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Do not use this version until QUALITY_UPDATE_COMPLETE.json exists.\n', 'utf-8')
    stats = {split: Counter() for split in ['train', 'validation']}
    actions = []
    with (output / 'HELD_FOR_VERIFICATION.jsonl').open('x', encoding='utf-8') as held, \
         (output / 'PAIR_REVIEW_STATUS.csv').open('x', encoding='utf-8-sig', newline='') as status_file:
        writer = csv.writer(status_file)
        writer.writerow(['split', 'pair_id', 'source_count', 'disposition', 'candidate_under_v1_policy',
                         'text_review_status', 'labels_changed', 'training_ready'])
        for split in ['train', 'validation']:
            with (output / f'{split}_pairs_all.jsonl').open('x', encoding='utf-8') as full, \
                 (output / f'{split}_pairs_candidates_review_pending.jsonl').open('x', encoding='utf-8') as candidates, \
                 (base / f'{split}_pairs_all.jsonl').open(encoding='utf-8') as originals, \
                 (audit / 'ALL_PAIRS_REVIEW.jsonl').open(encoding='utf-8') as full_audit:
                selected_audit = (json.loads(line) for line in full_audit)
                selected_audit = (p for p in selected_audit if p['split'] == split)
                for i, original_line in enumerate(originals):
                    if i % 500 == 0:
                        require_memory_floor()
                    original, pair = json.loads(original_line), next(selected_audit)
                    if any(pair[k] != v for k, v in original.items()) or pair['id'] != identifier([pair['input_glosses'], pair['target_vi']]):
                        raise ValueError('Audit does not preserve original pair identity/labels')
                    decision = review_decision(pair, notes.get((split, pair['id'])))
                    exported = {**pair, 'quality_review': decision}
                    line = json.dumps(exported, ensure_ascii=False) + '\n'
                    full.write(line)
                    stat = stats[split]
                    stat['all_pairs'] += 1
                    stat['source_rows'] += pair['source_count']
                    stat[decision['disposition']] += 1
                    if decision['candidate_under_v1_policy']:
                        candidates.write(line)
                        stat['candidates_review_pending'] += 1
                    if decision['disposition'] == 'HOLD_CONFIRMED_TEXT_ISSUE':
                        held.write(line)
                        stat['held_pairs'] += 1
                        stat['held_source_rows'] += pair['source_count']
                        actions.append([split, pair['id'], pair['source_count'],
                                        'HOLD_G2T_CANDIDATE_ONLY', not pair['review_flags'], False,
                                        pair['target_vi'], pair['target_vi'], decision['text_review_status'], decision['note']])
                    writer.writerow([split, pair['id'], pair['source_count'], decision['disposition'],
                                     decision['candidate_under_v1_policy'], decision['text_review_status'], False, False])
                if next(selected_audit, None) is not None:
                    raise ValueError('Extra audit pairs in split')
            if stats[split]['all_pairs'] != prepared['splits'][split]['unique_pairs'] or stats[split]['source_rows'] != prepared['splits'][split]['source_rows']:
                raise ValueError('Coverage differs from original prepared data')
    with (output / 'QUALITY_ACTIONS.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'pair_id', 'source_count', 'action', 'old_candidate_eligible',
                         'new_candidate_eligible', 'target_before', 'target_after', 'reason', 'evidence_note'])
        writer.writerows(actions)
    for relative, digest in dependencies.items():
        if file_hash(root / relative) != digest:
            raise ValueError('Evidence changed during update')
    for split in ['train', 'validation']:
        if file_hash(root / 'data/splits' / f'{split}.csv') != prepared['source_hashes'][split]:
            raise ValueError('Original split changed')
    result = {'status': 'REVIEW_ONLY_NOT_TRAINING_READY', 'version': 'G2T_QUALITY_V2_20261211',
              'splits': stats, 'target_relocation_patches': 0,
              'reason_no_target_relocation': 'Every selected source identity and vocabulary reference matches the pinned originals; no verified replacement target.',
              'candidate_policy': 'Original v1 heuristic eligibility, minus confirmed text-issue holds; additional heuristic flags do not automatically delete pairs.',
              'all_pairs_preserved': True, 'labels_changed': False, 'original_sources_changed': False,
              'split_reassigned': False, 'models_changed': False, 'test_used': False, 'training_started': False,
              'training_ready': False, 'dependencies': dependencies,
              'source_hashes': prepared['source_hashes'], 'train_validation_overlap': prepared['train_validation_overlap'],
              'provenance_reference': 'data/derived/gloss_to_text/v1_20261211_complete/source_provenance.csv',
              'script_sha256': file_hash(Path(__file__)),
              'artifacts': {p.name: {'bytes': p.stat().st_size, 'sha256': file_hash(p)} for p in output.iterdir() if p.name != 'INCOMPLETE'}}
    (output / 'QUALITY_UPDATE_COMPLETE.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf-8')
    (output / 'INCOMPLETE').unlink()
    print(json.dumps({k: v for k, v in result.items() if k != 'artifacts'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.output)
