"""Text diagnostics for the frozen 1,707 G2T review pairs, never label reconstruction."""
from __future__ import annotations

import re
from collections import Counter

from scripts.audit_gloss_to_text_all import context_markers, mask_phrases, people, words
from scripts.prepare_gloss_to_text_data import canon

# Fixed text rules, not fitted to model predictions or held-out benchmark scores.
NOUN_COMPOUNDS = ['anh hùng', 'anh đào', 'tiếng anh', 'anh văn', 'anh quốc', 'nước anh',
                  'em bé', 'bạn bè', 'họ hàng', 'họ tên']
NONMODAL_COMPOUNDS = ['trở nên', 'cho nên', 'tạo nên', 'làm nên', 'rẽ sang phải', 'quẹo phải']
SMALL_NUMBERS = {'một': '1', 'hai': '2', 'bốn': '4', 'sáu': '6', 'bảy': '7',
                 'tám': '8', 'chín': '9', 'mười': '10'}
NUMBER_WORDS = set(SMALL_NUMBERS) | {'ba', 'năm', 'lăm', 'mốt', 'tư', 'mươi', 'trăm',
                                           'nghìn', 'ngàn', 'triệu', 'tỷ', 'tỉ', 'rưỡi'}
NUMBER_FLAGS = {'number_representation_needs_review', 'explicit_number_difference', 'explicit_number_presence_gap'}
ALIASES = {'negative_marker_gap': 'predicate_negative_gap',
           'modality_marker_gap': 'modal_gap_after_context', 'question_cue_gap': 'question_cue_still_missing'}

# New bounded text readings of train examples. These are not RGB/VSL judgments.
MANUAL_TEXT_NOTES = {
    '5271847e': ('P0_POLARITY_SCOPE', 'Bạn ổn chắc không / Bạn chắc không ổn khác vị trí và phạm vi không; cần RGB/ngữ cảnh.', False),
    '7fbae166': ('P0_NEGATION_NOT_EXPLICIT', 'Target ghi không uống rượu, gloss chỉ ghi tôi-rượu-uống; chưa biết tín hiệu phủ định có ở video hay không.', False),
    '2c6f9985': ('P0_NEGATION_SCOPE', 'Gloss có không trong câu đi làm muộn; target hỏi tại sao đi làm muộn. Không tự bỏ không.', False),
    '0de24786': ('P0_NEGATIVE_IDIOM', 'Gloss có lâu rồi-không-gặp; target gặp bạn lâu rồi thiếu không. Chưa áp đặt nhãn thay thế.', False),
    '3a7e5f76': ('P1_TEMPORAL_QUESTION', 'Khi nào tham gia / đã bao giờ tham gia chưa khác chức năng hỏi thời điểm và trải nghiệm.', False),
    '744cc644': ('P1_RHETORICAL_NEGATION', 'Hỏi muốn lỡ chuyến bay không / không muốn lỡ chuyến bay chứ khác phạm vi phủ định và sắc thái hỏi.', False),
    '039abd1a': ('P1_MODAL_QUESTION', 'Đi làm cái gì / có muốn đi làm cái gì không có thêm tình thái muốn; chưa sửa target.', False),
    '14419235': ('P1_TEMPORAL_PARAPHRASE', 'Đóng cửa lúc5 và không đóng cửa cho đến5 có thể diễn đạt cùng mốc thời gian; không chứng minh lỗi chỉ bằng từ không.', False),
    '12cd46cb': ('P1_RESPONSE_SCOPE', 'Không ở cuối gloss so với Không, ở đầu target có thể là lời đáp; chưa xác minh phạm vi.', False),
    '1ff04342': ('P1_ATTRIBUTE_UNDERSPECIFIED', 'Target thêm thuộc tính không kê đơn của kem dưỡng da, gloss không ghi rõ thuộc tính đó.', False),
    '23316099': ('P1_CONDITIONAL_REQUEST', 'Target thêm nếu và có thể ở lời yêu cầu đổi phòng; gloss rút gọn nên chưa chứng minh sai nghĩa.', False),
    '147ef876': ('NUMBER_TEXT_EXPLAINED', 'Cả3 / Cả ba cùng số lượng ở mức chữ; việc thêm bạn còn cần xem vai trò danh từ/đại từ.', True),
    '62133028': ('NUMBER_TEXT_EXPLAINED', '3 ngày / Ba ngày cùng cách viết số; target thêm tôi vẫn là vấn đề riêng.', True),
    '99cb8fa4': ('NUMBER_TEXT_EXPLAINED', 'Cột3 / Ba cột có cùng chữ số3 viết bằng chữ.', True),
    '510c359c': ('NUMBER_TEXT_EXPLAINED', '20 / Hai mươi là cùng số ở mẫu số độc lập.', True),
    '63026230': ('NUMBER_TEXT_EXPLAINED', '14 / Mười bốn là cùng số ở mẫu số độc lập.', True),
    '6e990ee6': ('NUMBER_TEXT_EXPLAINED', '15 / Mười lăm là cùng số ở mẫu số độc lập.', True),
    '810a3305': ('NUMBER_TEXT_EXPLAINED', '5-10 / Năm và mười là cùng dãy số trong cặp này.', True),
    'c180b174': ('NUMBER_TEXT_EXPLAINED', '12 / một tá tương đương12; chỉ giải thích cờ số, không chứng nhận cả câu.', True),
    'bda0931f': ('NUMBER_TEXT_EXPLAINED', '2km vuông / 2 km vuông chỉ khác khoảng trắng trước đơn vị.', True),
    'c66fdd8c': ('NUMBER_TEXT_EXPLAINED', 'Lầu năm (tầng5) / lầu năm: chữ số5 nằm trong chú giải tương đương có sẵn.', True),
    'cca78ab8': ('NUMBER_TEXT_EXPLAINED', '1,2,3,4,5 / Một,hai,ba,bốn,năm cùng dãy số; kế thừa đối chiếu văn bản trước.', True),
    '698f1468': ('NUMBER_TEXT_EXPLAINED', '15 phút30 giây = mười lăm phút rưỡi; kế thừa đối chiếu từ vựng trước.', True),
    '5e29225f': ('NUMBER_TEXT_EXPLAINED', '1 ít / một ít cùng biểu thức định lượng không xác định, không diễn giải là đúng1 đơn vị.', True),
    'cf96551e': ('NUMBER_TEXT_EXPLAINED', '1 ít quả quất / một ít quả quất: cờ khác cách viết, không phải chứng minh đổi lượng.', True),
    '2dfe48b1': ('P1_ARTICLE_AND_QUANTITY_SCOPE', 'Target thêm một bí mật trong khi vẫn giữ hai người bạn; cần phân biệt quán từ và số lượng.', False),
    '3612f2c3': ('P1_ARTICLE_AND_QUANTITY_SCOPE', 'Hai token1 trong gloss có thể gồm từ chỉ một số tự nhiên và số1 so sánh; chưa tự xóa token.', False),
    '2276ffa9': ('P0_QUANTITY_ATTACHMENT', 'Số2 nằm gần tấm kính trong gloss, target ghi hai công nhân và một tấm kính; cần xác minh số bổ nghĩa cho danh từ nào.', False),
}


def refined_markers(text, question_context=False):
    original = canon(text)
    clauses = [x.strip() for x in re.findall(r'.+?(?:[.!?…]+(?=\s|$)|$)', original) if words(x)] or [original]
    analyzed = []
    final_khong_question = False
    protected_negative_compound = False
    for i, clause in enumerate(clauses):
        working = mask_phrases(clause, NONMODAL_COMPOUNDS)
        working = re.sub(r'^(?:vâng,\s*)?phải\s*,', '', working)
        is_no_response = bool(re.fullmatch(r'không\s*[.!?…]*', working))
        if is_no_response:
            working = ''
        why_not = bool(re.search(r'\b(?:tại sao|vì sao|sao lại)\b', clause))
        clause_question = clause.endswith('?') or (question_context and i == len(clauses) - 1)
        last_khong = bool(clause_question and not why_not and re.search(r'\bkhông\s*[?!.…]*$', working))
        if last_khong:
            working = re.sub(r'\b(?:phải\s+)?không\s*[?!.…]*$', '', working)
        final_khong_question |= last_khong
        markers = context_markers(working)
        # "không trung thực" is a negated adjective, not the noun "không trung" (sky).
        if re.search(r'\bkhông\s+trung\s+thực\b', working):
            markers['predicate_negatives'] = sorted(set(markers['predicate_negatives']) | {'không'})
            protected_negative_compound = True
        markers['discourse_no'] |= is_no_response
        analyzed.append(markers)
    result = {key: sorted({value for a in analyzed for value in a[key]})
              for key in ['predicate_negatives', 'modals']}
    for key in ['question_cue', 'yes_no_cue', 'discourse_no', 'lexical_nonnegative_phrase']:
        result[key] = any(a[key] for a in analyzed)
    extra_cue = bool(re.search(r'\bbao\s+(?:nhiêu|giờ|lâu|xa)\b', original))
    final_particle = bool(re.search(r'\b(?:à|hả|ư|nhỉ|chứ)\s*[?!.…]*$', original))
    result['question_cue'] = result['question_cue'] or extra_cue or final_particle or final_khong_question
    result['people'] = people(mask_phrases(original, NOUN_COMPOUNDS))
    result['context_evidence'] = {
        'extra_question_phrase': extra_cue, 'terminal_question_particle': final_particle,
        'terminal_khong_in_question_context': final_khong_question,
        'question_clauses': sum(x.endswith('?') for x in clauses),
        'protected_negative_trung_thuc': protected_negative_compound,
        'noun_compounds': [x for x in NOUN_COMPOUNDS if re.search(r'(?<!\w)' + re.escape(x) + r'(?!\w)', original)],
        'nonmodal_compounds': [x for x in NONMODAL_COMPOUNDS if re.search(r'(?<!\w)' + re.escape(x) + r'(?!\w)', original)],
    }
    return result


def numeral_signature(text):
    text = canon(text)
    digits = Counter(re.findall(r'(?<!\w)\d+(?:[.,]\d+)*[a-z]?(?!\w)', text))
    forms = []
    seq = words(text)
    for i, word in enumerate(seq):
        if word not in SMALL_NUMBERS:
            continue
        before = seq[i - 1] if i else ''
        after = seq[i + 1] if i + 1 < len(seq) else ''
        year_unit = after == 'năm' and word in {'một', 'hai', 'bốn', 'sáu', 'bảy', 'tám', 'chín', 'mười'}
        if before in NUMBER_WORDS or (after in NUMBER_WORDS and not year_unit):
            continue
        if word == 'một' and after in {'số', 'ít', 'vài'}:
            continue
        digits[SMALL_NUMBERS[word]] += 1
        forms.append([word, SMALL_NUMBERS[word]])
    return digits, forms


def number_spelling_equivalence(source, target):
    source_sig, source_forms = numeral_signature(source)
    target_sig, target_forms = numeral_signature(target)
    if source_sig and source_sig == target_sig and (source_forms or target_forms):
        return {'numeral_signature': dict(source_sig), 'source_word_forms': source_forms,
                'target_word_forms': target_forms, 'meaning_scope': 'numeral-notation alarm only, not whole-sentence semantics'}
    return None


def pending_review(pair, prior_note=None):
    if pair['quality_review']['disposition'] != 'REVIEW_PENDING':
        raise ValueError('Only the frozen pending cohort may be processed')
    if prior_note and (prior_note['split'] != pair['split'] or prior_note['pair_id'] != pair['id']):
        raise ValueError('Evidence belongs to another pair or split')
    source, target = ' '.join(pair['input_glosses']), pair['target_vi']
    is_question = target.rstrip().endswith('?')
    sm, tm = refined_markers(source, is_question), refined_markers(target, is_question)
    first_gloss = canon(pair['input_glosses'][0]).strip('.,!?… ')
    if first_gloss == 'không' and re.match(r'^(?:ồ,\s*)?không\s*[,\.]', canon(target)):
        sm = refined_markers(' '.join(pair['input_glosses'][1:]), is_question)
        sm['context_evidence']['paired_initial_no_response'] = True
    number_evidence = number_spelling_equivalence(source, target)
    flag_origins = {}
    for origin, flags in [('v1_preparation', pair['review_flags']), ('v2_full_text', pair['full_review']['flags'])]:
        for flag in flags:
            flag_origins.setdefault(flag, []).append(origin)
    if pair['target_variants_for_input'] > 1:
        flag_origins['multiple_target_references'] = ['within_split_reference_groups']
    for flag in pair['full_review']['structural_flags']:
        flag_origins[flag] = ['structural_audit']
    if not flag_origins:
        raise ValueError('Frozen pending pair has no recorded review reason')
    decisions = []
    note_status = prior_note['text_review_status'] if prior_note else ''
    manual = next((value for prefix, value in MANUAL_TEXT_NOTES.items()
                   if pair['split'] == 'train' and pair['id'].startswith(prefix)), None)
    for flag, origins in sorted(flag_origins.items()):
        equivalent, reason, evidence = False, 'UNRESOLVED_SOURCE_CONTEXT', {}
        normalized_flag = ALIASES.get(flag, flag)
        if normalized_flag == 'predicate_negative_gap':
            equivalent = sm['predicate_negatives'] == tm['predicate_negatives']
            reason = 'PREDICATE_MARKERS_AGREE_AFTER_CONTEXT' if equivalent else 'PREDICATE_NEGATION_CONTEXT_REQUIRED'
            evidence = {'source': sm['predicate_negatives'], 'target': tm['predicate_negatives'],
                        'source_context': sm['context_evidence'], 'target_context': tm['context_evidence']}
        elif normalized_flag == 'modal_gap_after_context':
            equivalent = sm['modals'] == tm['modals']
            reason = 'MODAL_MARKERS_AGREE_AFTER_CONTEXT' if equivalent else 'MODALITY_OR_GLOSS_UNDERSPECIFICATION'
            evidence = {'source': sm['modals'], 'target': tm['modals'],
                        'source_context': sm['context_evidence'], 'target_context': tm['context_evidence']}
        elif normalized_flag == 'question_cue_still_missing':
            equivalent = not is_question or sm['question_cue']
            reason = 'EXPLICIT_TEXT_QUESTION_CUE_FOUND' if equivalent else 'QUESTION_CONTEXT_NOT_WRITTEN_IN_GLOSS'
            evidence = {'source_question_cue': sm['question_cue'], 'source_context': sm['context_evidence']}
        elif flag == 'person_word_inventory_difference':
            equivalent = sm['people'] == tm['people']
            reason = 'PERSON_INVENTORY_AGREES_AFTER_NOUN_COMPOUNDS' if equivalent else 'PERSON_ROLE_OR_COREFERENCE_CONTEXT_REQUIRED'
            evidence = {'source': sm['people'], 'target': tm['people'],
                        'source_noun_compounds': sm['context_evidence']['noun_compounds'],
                        'target_noun_compounds': tm['context_evidence']['noun_compounds']}
        elif flag in NUMBER_FLAGS:
            equivalent = bool(number_evidence) or note_status == 'NUMBER_NOTATION_EXPLAINED' or bool(manual and manual[2])
            reason = 'NUMERAL_NOTATION_ALARM_EXPLAINED' if equivalent else 'QUANTITY_OR_NUMERAL_CONTEXT_REQUIRED'
            evidence = number_evidence or ({'bounded_text_note': manual[1]} if manual and manual[2] else
                       {'prior_text_note': prior_note['evidence_note']} if equivalent else {})
        elif flag == 'low_content_word_overlap':
            equivalent = note_status == 'LEXICAL_DIFFERENCE_EXPLAINED' or bool(prior_note and pair['id'].startswith('8f43d7cb'))
            reason = 'PRIOR_TEXT_REVIEW_EXPLAINS_LEXICAL_DIFFERENCE' if equivalent else 'LEXICAL_CONTEXT_REQUIRED'
            evidence = {'prior_text_note': prior_note['evidence_note']} if prior_note else {}
        elif flag in {'same_input_operator_variants', 'critical_target_variant', 'multiple_target_references'}:
            reason = 'MULTI_REFERENCE_CONTEXT_REQUIRED'
        elif flag.startswith('target_') or flag in {'unbalanced_target_delimiters', 'suspected_mojibake'}:
            reason = 'VIETNAMESE_TARGET_LANGUAGE_REVIEW_REQUIRED'
        decisions.append({'flag': flag, 'origins': origins,
                          'outcome': 'TEXT_ALARM_EXPLAINED' if equivalent else 'NEEDS_CONTEXT',
                          'reason': reason, 'evidence': evidence})
    unresolved = [x['flag'] for x in decisions if x['outcome'] == 'NEEDS_CONTEXT']
    explained = [x['flag'] for x in decisions if x['outcome'] == 'TEXT_ALARM_EXPLAINED']
    return {'review_method': 'DETERMINISTIC_TEXT_CONTEXT_DIAGNOSTICS_WITH_PINNED_SOURCE_LINEAGE',
            'status': 'TEXT_ALARMS_EXPLAINED_SEMANTIC_UNVERIFIED' if not unresolved else 'TEXT_REVIEWED_SIGN_CONTEXT_REQUIRED',
            'explained_flags': explained, 'unresolved_flags': unresolved, 'flag_decisions': decisions,
            'additional_bounded_text_review': {'priority': manual[0], 'note': manual[1], 'verification': 'TEXT_ONLY_NOT_RGB'} if manual else None,
            'semantic_certified': False, 'expert_vsl_review': False, 'rgb_reviewed': False,
            'labels_changed': False, 'training_ready': False}
