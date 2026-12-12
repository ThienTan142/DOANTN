"""Whole-corpus, local-only G2T text audit; no rewriting or semantic certification."""
from __future__ import annotations
import argparse
import csv
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from scripts.prepare_gloss_to_text_data import canon, file_hash, identifier, require_memory_floor

LEXICAL_KHONG = ['không khí', 'không gian', 'hàng không', 'không quân', 'không vận', 'không phận', 'không trung', 'hư không']
NONMODAL = ['bên phải', 'phía phải', 'tay phải', 'đằng phải', 'rẽ phải', 'cần tây', 'cần cẩu', 'cần câu']
NEGATIVES = {'không', 'chưa', 'đừng', 'chẳng', 'chớ'}
MODALS = {'nên', 'muốn', 'cần', 'phải'}
WH = {'gì', 'ai', 'đâu', 'sao', 'mấy', 'nào'}
NUM_WORDS = {'một', 'hai', 'ba', 'bốn', 'năm', 'sáu', 'bảy', 'tám', 'chín', 'mười', 'trăm', 'nghìn', 'ngàn', 'triệu', 'tỷ', 'tỉ', 'rưỡi', 'nửa'}
STOP = {'là', 'của', 'và', 'thì', 'vâng', 'ồ', 'ờ', 'à', 'ừ', 'ạ', 'nhé', 'nhỉ', 'vậy', 'rằng', 'đã', 'đang', 'sẽ', 'mà', 'nữa', 'các', 'những'}
PERSON_PHRASES = ['chúng tôi', 'chúng ta', 'chúng mình', 'các bạn', 'anh ấy', 'anh ta', 'cô ấy', 'bà ấy', 'ông ấy', 'tôi', 'bạn', 'họ', 'nó', 'mình', 'tớ', 'tao', 'anh', 'chị', 'em']
LANGUAGE_FLAGS = {'target_question_word_order_candidate', 'target_meeting_emotion_candidate',
                  'target_short_final_modal_candidate', 'target_repeated_function_word',
                  'unbalanced_target_delimiters', 'target_contains_pipe', 'foreign_script_in_target',
                  'suspected_mojibake'}
SEMANTIC_FLAGS = {'predicate_negative_gap', 'modal_gap_after_context', 'question_cue_still_missing',
                  'explicit_number_difference', 'explicit_number_presence_gap', 'person_word_inventory_difference',
                  'same_input_operator_variants'}


def words(text):
    return re.findall(r'[^\W_]+', canon(text), re.UNICODE)


def mask_phrases(text, phrases):
    for phrase in sorted(phrases, key=len, reverse=True):
        text = re.sub(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', ' ', text)
    return text


def context_markers(text):
    original = canon(text)
    masked = mask_phrases(original, LEXICAL_KHONG + NONMODAL)
    discourse_no = bool(re.match(r'^(?:ồ,\s*)?không\s*,', masked))
    if discourse_no:
        masked = re.sub(r'^(?:ồ,\s*)?không\s*,', '', masked, count=1)
    original_words = set(words(original))
    yes_no = bool(re.search(r'\bcó\s+không\s*[?!.…]*$', original))
    yes_no = yes_no or bool(original.endswith('?') and 'không' in original_words and not (original_words & WH) and re.search(r'\bkhông\s*\?$', original))
    if yes_no:
        masked = re.sub(r'\b(?:phải\s+)?không\s*[?!.…]*$', '', masked)
    lexical = set(words(masked))
    modals = lexical & MODALS
    if re.search(r'\bcó\s+thể\b', masked):
        modals.add('có thể')
    return {'predicate_negatives': sorted(lexical & NEGATIVES), 'modals': sorted(modals),
            'yes_no_cue': yes_no, 'discourse_no': discourse_no,
            'lexical_nonnegative_phrase': any(phrase in original for phrase in LEXICAL_KHONG),
            'question_cue': '?' in original or bool(original_words & WH) or yes_no}


def people(text):
    remaining = canon(text)
    found = []
    for phrase in PERSON_PHRASES:
        pattern = r'(?<!\w)' + re.escape(phrase) + r'(?!\w)'
        if re.search(pattern, remaining):
            found.append(phrase)
            remaining = re.sub(pattern, ' ', remaining)
    return sorted(found)


def analyze_pair(pair):
    source, target = ' '.join(pair['input_glosses']), pair['target_vi']
    sm, tm = context_markers(source), context_markers(target)
    flags, structural, evidence, explained = [], [], {}, []
    def flag(name, detail):
        flags.append(name)
        evidence[name] = detail
    for value in [*pair['input_glosses'], target]:
        if '\ufffd' in value:
            structural.append('replacement_character')
        if any(ord(c) < 32 and c not in '\r\n\t' for c in value):
            structural.append('control_character')
    if not target.strip() or not pair['input_glosses']:
        structural.append('empty_input_or_target')
    if sm['predicate_negatives'] != tm['predicate_negatives']:
        flag('predicate_negative_gap', [sm['predicate_negatives'], tm['predicate_negatives']])
    elif 'negative_marker_gap' in pair['review_flags']:
        explained.append('negative_marker_gap')
    if sm['modals'] != tm['modals']:
        flag('modal_gap_after_context', [sm['modals'], tm['modals']])
    elif 'modality_marker_gap' in pair['review_flags']:
        explained.append('modality_marker_gap')
    if target.rstrip().endswith('?') and not sm['question_cue']:
        flag('question_cue_still_missing', 'Target is a question; no explicit source cue matched the registered detector.')
    elif 'question_cue_gap' in pair['review_flags']:
        explained.append('question_cue_gap')
    if 'critical_target_variant' in pair['review_flags']:
        flag('same_input_operator_variants', 'Original within-split targets have different marker signatures; not proof of contradictory meaning.')
    number_pattern = r'(?<!\w)\d+(?:[.,]\d+)*[a-z]?(?!\w)'
    sn, tn = Counter(re.findall(number_pattern, canon(source))), Counter(re.findall(number_pattern, canon(target)))
    if sn != tn:
        if sn and tn:
            flag('explicit_number_difference', [dict(sn), dict(tn)])
        else:
            other = set(words(source if not sn else target))
            name = 'number_representation_needs_review' if other & NUM_WORDS else 'explicit_number_presence_gap'
            flag(name, [dict(sn), dict(tn)])
    sp, tp = people(source), people(target)
    if sp != tp:
        flag('person_word_inventory_difference', [sp, tp])
    text = canon(target)
    subject = r'(?:bạn|anh|chị|em|tôi|chúng tôi|chúng ta)'
    if re.fullmatch(subject + r' (?:chắc chắn|sẵn sàng|khỏe|rảnh|bận) có không\?', text):
        flag('target_question_word_order_candidate', target)
    if re.fullmatch(subject + r' gặp (?:vui|vui vẻ|buồn|hạnh phúc)[.!?]?', text):
        flag('target_meeting_emotion_candidate', target)
    if len(words(target)) <= 9 and re.match('^' + subject + r' ', text) and re.search(r'\b(?:muốn|cần|có thể)[.!?]?$', text):
        body = words(target)
        if sum(body.count(x) for x in ('tôi', 'bạn', 'anh', 'chị', 'em')) == 1 and set(body) & {'ăn', 'uống', 'mua', 'bán', 'đọc', 'xem', 'học', 'tìm', 'nấu'}:
            flag('target_short_final_modal_candidate', target)
    if re.search(r'\b(của|là|và|đã|đang|sẽ|ở)\s+\1\b', text):
        flag('target_repeated_function_word', target)
    if target.count('(') != target.count(')') or target.count('[') != target.count(']') or target.count('“') != target.count('”') or target.count('"') % 2:
        flag('unbalanced_target_delimiters', target)
    if '|' in target:
        flag('target_contains_pipe', target)
    if re.search(r'[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]', target):
        flag('foreign_script_in_target', target)
    if re.search(r'Ã[¡¢£¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿]|á[»º]|Ä‘|Æ[°¡]|â€™|ï¿½', target):
        flag('suspected_mojibake', target)
    sw, tw = set(words(source)) - STOP, set(words(target)) - STOP
    overlap = len(sw & tw) / max(1, len(sw | tw))
    if len(sw) >= 2 and len(tw) >= 3 and overlap < .25:
        flag('low_content_word_overlap', {'source_only': sorted(sw - tw), 'target_only': sorted(tw - sw)})
    ratio = len(words(target)) / max(1, len(words(source)))
    if ratio > 3 or ratio < .35:
        flag('extreme_text_length_ratio', ratio)
    if structural:
        category = 'STRUCTURAL_REVIEW'
    elif set(flags) & SEMANTIC_FLAGS:
        category = 'VSL_CONTEXT_REVIEW'
    elif set(flags) & LANGUAGE_FLAGS:
        category = 'VIETNAMESE_TEXT_REVIEW'
    elif flags:
        category = 'LEXICAL_OR_FORMAT_REVIEW'
    elif pair['target_variants_for_input'] > 1:
        category = 'MULTI_REFERENCE_REVIEW'
    else:
        category = 'NO_ADDITIONAL_AUTOMATED_FLAGS'
    return {'flags': flags, 'structural_flags': sorted(set(structural)), 'evidence': evidence,
            'explained_or_ambiguous_previous_flags': explained, 'source_markers': sm, 'target_markers': tm,
            'lexical_jaccard': overlap, 'text_length_ratio': ratio, 'category': category,
            'confirmed_semantic_error': False}


def audit_all(data: Path, output: Path):
    require_memory_floor()
    data, output = data.resolve(), output.resolve()
    manifest = json.loads((data / 'PREPARATION_COMPLETE.json').read_text('utf-8'))
    before = {name: file_hash(data / name) for name in manifest['artifacts']}
    if any(before[name] != record['sha256'] for name, record in manifest['artifacts'].items()):
        raise ValueError('Prepared data hash mismatch')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Do not treat partial review as complete.\n', 'utf-8')
    script_hash = file_hash(Path(__file__))
    summary = {'scope': 'all distinct prepared train and validation pairs', 'splits': {},
               'rules_frozen_before_validation': True, 'detector_sha256': script_hash,
               'thresholds': {'low_lexical_jaccard': .25, 'long_ratio': 3, 'short_ratio': .35},
               'test_used': False, 'training': False, 'models_loaded': False, 'labels_changed': False,
               'semantic_accuracy': 'NOT_MEASURED', 'all_pairs_expert_semantic_review': False}
    with (output / 'ALL_PAIRS_REVIEW.csv').open('x', encoding='utf-8-sig', newline='') as ch, \
         (output / 'ALL_PAIRS_REVIEW.jsonl').open('x', encoding='utf-8') as jh:
        writer = csv.writer(ch)
        writer.writerow(['split', 'pair_id', 'source_count', 'gloss', 'target_vi_original', 'previous_flags',
                         'additional_flags', 'structural_flags', 'category', 'evidence', 'source_key_example'])
        for split in ('train', 'validation'):
            stat = {'pairs': 0, 'source_rows': 0, 'previously_unflagged_pairs': 0,
                    'previously_unflagged_with_additional_flags': 0, 'pairs_with_additional_flags': 0,
                    'structural_flag_pairs': 0, 'categories': Counter(), 'flags': Counter(),
                    'previous_flags_explained_or_ambiguous': Counter()}
            with (data / f'{split}_pairs_all.jsonl').open(encoding='utf-8') as source:
                for line in source:
                    if stat['pairs'] % 200 == 0:
                        require_memory_floor()
                    pair = json.loads(line)
                    if pair['split'] != split or identifier([pair['input_glosses'], pair['target_vi']]) != pair['id']:
                        raise ValueError('Pair identity mismatch')
                    result = analyze_pair(pair)
                    stat['pairs'] += 1
                    stat['source_rows'] += pair['source_count']
                    stat['categories'][result['category']] += 1
                    stat['flags'].update(result['flags'])
                    stat['previous_flags_explained_or_ambiguous'].update(result['explained_or_ambiguous_previous_flags'])
                    stat['pairs_with_additional_flags'] += bool(result['flags'])
                    stat['structural_flag_pairs'] += bool(result['structural_flags'])
                    if not pair['review_flags']:
                        stat['previously_unflagged_pairs'] += 1
                        stat['previously_unflagged_with_additional_flags'] += bool(result['flags'] or result['structural_flags'])
                    jh.write(json.dumps({**pair, 'full_review': result}, ensure_ascii=False) + '\n')
                    writer.writerow([split, pair['id'], pair['source_count'], pair['input_text'], pair['target_vi'],
                                     ' | '.join(pair['review_flags']), ' | '.join(result['flags']),
                                     ' | '.join(result['structural_flags']), result['category'],
                                     json.dumps(result['evidence'], ensure_ascii=False), pair['source_key_example']])
            if stat['pairs'] != manifest['splits'][split]['unique_pairs'] or stat['source_rows'] != manifest['splits'][split]['source_rows']:
                raise ValueError('Incomplete split coverage')
            summary['splits'][split] = stat
    conn = sqlite3.connect(f'file:{(data / "pair_index.sqlite3").as_posix()}?mode=ro', uri=True)
    try:
        groups = []
        for split, key, variants, critical in conn.execute('SELECT split,gloss_key,variants,critical_variants FROM groups WHERE variants>1 ORDER BY split,gloss_key'):
            values = [dict(zip(['input_glosses', 'target_vi', 'source_count', 'previous_flags'], row))
                      for row in conn.execute('SELECT gloss_json,target,source_count,flags FROM pairs WHERE split=? AND gloss_key=? ORDER BY target', (split, key))]
            for value in values:
                value['input_glosses'] = json.loads(value['input_glosses'])
                value['previous_flags'] = json.loads(value['previous_flags'])
            groups.append({'split': split, 'gloss_group': key, 'target_variants': variants,
                           'critical_marker_variants': critical, 'pairs': values})
        (output / 'MULTI_REFERENCE_GROUPS.json').write_text(json.dumps(groups, ensure_ascii=False, indent=2), 'utf-8')
        summary['multi_reference_groups_exported'] = len(groups)
    finally:
        conn.close()
    if before != {name: file_hash(data / name) for name in manifest['artifacts']} or script_hash != file_hash(Path(__file__)):
        raise ValueError('Data or detector changed during review')
    summary['all_pairs_covered'] = sum(x['pairs'] for x in summary['splits'].values())
    summary['source_rows_covered'] = sum(x['source_rows'] for x in summary['splits'].values())
    summary['status'] = 'COMPLETE_AUTOMATED_TEXT_AUDIT_SEMANTIC_REVIEW_PENDING'
    summary['artifacts'] = {p.name: {'bytes': p.stat().st_size, 'sha256': file_hash(p)}
                            for p in output.iterdir() if p.name != 'INCOMPLETE'}
    (output / 'AUDIT_COMPLETE.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), 'utf-8')
    (output / 'INCOMPLETE').unlink()
    print(json.dumps({k: v for k, v in summary.items() if k != 'artifacts'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit_all(args.data, args.output)
