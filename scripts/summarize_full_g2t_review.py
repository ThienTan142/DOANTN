"""Save bounded text adjudications separately from the immutable full G2T audit."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from scripts.prepare_gloss_to_text_data import file_hash, require_memory_floor

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'data/derived/gloss_to_text/full_review_v1_20261211'
REPORT = ROOT / 'reports/gloss_to_text_data_v1_20261211'

# Text-only observations, not RGB/VSL adjudications or permission to rewrite labels.
PAIR_NOTES = {
    '00193849': ('AWKWARD_TARGET_TEXT', 'Trật tự “chắc chắn có không?” không tự nhiên; chưa thay target.'),
    '04256524': ('NUMBER_NOTATION_EXPLAINED', '1 cây kem / một cây kem; 5000 giữ nguyên. Không xác minh mọi thành phần nghĩa.'),
    '04da32ad': ('NUMBER_NOTATION_EXPLAINED', '7h 30 / 7 giờ 30.'),
    '0eb50ca1': ('NUMBER_NOTATION_EXPLAINED', '2 000 000 / 2.000.000. Cờ anh/bạn vẫn cần xem ngữ cảnh.'),
    '1bd54f19': ('NUMBER_NOTATION_EXPLAINED', 'ba / 3 tuổi và 1 / một con gái; không phải đổi số.'),
    '1c22ad4b': ('NUMBER_NOTATION_EXPLAINED', '1 / một bàn; 9:45 giữ nguyên. “bảng” / “bàn” còn cần kiểm tra.'),
    '25a91f9b': ('NUMBER_NOTATION_EXPLAINED', '12h / 12 giờ.'),
    '28e49133': ('NUMBER_NOTATION_EXPLAINED', '2000 / 2.000.'),
    '3ce84e27': ('NUMBER_NOTATION_EXPLAINED', '260 000 / 260.000.'),
    '46df74bb': ('NUMBER_NOTATION_EXPLAINED', '2 000 / 2.000; câu đích vẫn có thể thiếu tự nhiên.'),
    '5bf3185b': ('CONTEXT_REQUIRED', 'To bình thường / Không to lắm có thể diễn đạt mức độ; không tự kết luận sai phủ định.'),
    '5d8d872e': ('NUMBER_NOTATION_EXPLAINED', '1 / một tuần, 3 giờ giữ nguyên. “Phải,” có thể là lời đáp; “nên” có thể là liên từ.'),
    '63fb8123': ('NUMBER_NOTATION_EXPLAINED', '10h / 10 giờ.'),
    '698f1468': ('LEXICAL_DIFFERENCE_EXPLAINED', '15 phút 30 giây tương đương mười lăm phút rưỡi.'),
    '8a8a87e5': ('NUMBER_NOTATION_EXPLAINED', '1 / một cô gái; 3 tuần giữ nguyên.'),
    '8f43d7cb': ('NUMBER_NOTATION_EXPLAINED', 'Ghép chữ số điện thoại 2 5 1 7 7 5 9 thành 2517759; thứ tự khớp.'),
    '9a3ce6c3': ('NUMBER_NOTATION_EXPLAINED', '12h / 12 giờ.'),
    'aab1440a': ('CONFIRMED_TARGET_FACT_ERROR', '“60 phút là nửa giờ” sai về quy đổi thời gian. Gloss có cả 60 và 30; chưa biết target hay gloss cần sửa theo video.'),
    'b2b6fbe2': ('LEXICAL_DIFFERENCE_EXPLAINED', 'Wifi / Wi-fi và thế nào / thì sao giải thích chênh lệch từ vựng.'),
    'bb0270a6': ('UNRESOLVED_QUANTITY_ALIGNMENT', 'Gloss có hai token 3, target có một số 3; vai trò học kỳ/tín chỉ chưa khớp rõ. Cần RGB/annotation gốc.'),
    'c41a0d07': ('NUMBER_NOTATION_EXPLAINED', '1 chút / một chút; 11:45 giữ nguyên.'),
    'cbf8b7f4': ('UNRESOLVED_QUANTITY_ALIGNMENT', 'Target có 10 ngày nghỉ nhưng gloss không ghi 10; 1 năm không giải thích được số ngày. Chưa xác định video ký gì.'),
    'cca78ab8': ('LEXICAL_DIFFERENCE_EXPLAINED', '1 2 3 4 5 / Một hai ba bốn năm cùng dãy số.'),
    'de34ef14': ('NUMBER_NOTATION_EXPLAINED', '15000 / 15.000.'),
    'e44a640a': ('NUMBER_NOTATION_EXPLAINED', '1hm / một héc-tô-mét, 100m / 100 mét; regex chữ số ban đầu không hiểu đủ đơn vị.'),
    'e7aeb43e': ('NUMBER_NOTATION_EXPLAINED', '1 / một tháng; 1000 nhân dân tệ giữ nguyên.'),
    'f601f31b': ('NUMBER_NOTATION_EXPLAINED', '1 / một ngày; 2 lần giữ nguyên.'),
    'f9f05bab': ('AWKWARD_TARGET_TEXT', '“Bạn gặp vui” thiếu tự nhiên; có target khác cùng nhóm là lời chào rất vui được gặp bạn. Chưa thay nhãn.'),
    'ff115555': ('NUMBER_NOTATION_EXPLAINED', '300 000 / 300.000.'),
    'ffd5fb0f': ('CONFIRMED_TEXT_PAIR_MISMATCH', 'Gloss về mỗi sáng uống hộp sữa để cao lớn; target về đại sứ phát biểu. Lệch chủ đề rõ trong hai hàng train của ID_sentence10039; chưa biết phía nào đúng RGB.'),
    '482eb81c': ('LEXICAL_DIFFERENCE_EXPLAINED', '1 số người / vài người giải thích chênh lệch từ vựng; không coi 1 là số đếm chính xác ở đây.'),
    '514a755e': ('NUMBER_NOTATION_EXPLAINED', '2 miền / Hai miền; 1975 giữ nguyên.'),
    'd6d4c2f9': ('NUMBER_NOTATION_EXPLAINED', '5m / 5 m và 3m / 3 m.'),
}

GROUP_NOTES = {
    '15c8e768': ('SURFACE_VARIANT', 'Khác hoa/thường và dấu câu; “không khí” không phải phủ định.'),
    '17f85cf0': ('DISCOURSE_CONTEXT', 'Ồ, không là lời đáp/cảm thán, không tự động phủ định việc quên.'),
    '2af694b8': ('PARTICLE_VARIANT', 'Khi nào / Khi nào vậy; target lặp trong nhóm canonical do input khác case/khoảng trắng.'),
    '4084edfa': ('TARGET_FLUENCY_REVIEW', 'Rồi tiếp theo gì ít tự nhiên hơn Rồi, tiếp theo là gì; chưa đổi nhãn.'),
    '5eeaa09e': ('QUESTION_VARIANT', 'Chuyện gì vậy / Có chuyện gì vậy gần nghĩa ở mức chữ.'),
    '7d739ac1': ('PUNCTUATION_VARIANT', 'Khác dấu ! và dấu chấm.'),
    'a84871a9': ('QUESTION_CONTEXT', 'Các kiểu hỏi gì/không/sao có sắc thái khác; không gộp/xóa tự động.'),
    'b5b859b8': ('DEGREE_VARIANT', 'Có/không có quá khác mức nhấn mạnh.'),
    'cfdf5efa': ('WORD_ORDER_PARAPHRASE', 'Bạn tên gì / Tên bạn là gì cùng nội dung hỏi tên ở mức chữ.'),
    'cffdc514': ('POLARITY_CONTEXT', 'Tại sao / Tại sao không khác cách đặt vấn đề; cần ngữ cảnh.'),
    'd73d4cf5': ('PARTICLE_VARIANT', 'Khác tiểu từ thế.'),
    'dbc36284': ('ASPECT_CONTEXT', 'Đang / đã khác thể-thời; gloss không ghi rõ để phân giải.'),
    'de875550': ('TARGET_FLUENCY_REVIEW', 'Bạn gặp vui so với Vâng, rất vui được gặp bạn; chưa áp đặt lời chào lên mọi video.'),
    'e5632c69': ('MODALITY_CONTEXT', 'Target có/không có muốn; cần ngữ cảnh, không tự thêm tình thái.'),
    'fec6a01d': ('ASPECT_CONTEXT', 'Vừa đọc / đang đọc khác thể-thời; input thiếu cue rõ.'),
    '21633bfe': ('TARGET_FLUENCY_AND_VOICE', 'Thông báo mới được đưa ra / đã đưa ra thông báo mới khác cấu trúc và độ tự nhiên; không dùng nhóm validation để chỉnh tiêu chí train.'),
    '8c6b3efc': ('ASPECT_AND_PARTICLE_CONTEXT', 'Đi / đang đi và tiểu từ vậy; không tự giả định tương đương hoàn toàn.'),
    'b13e0857': ('LEXICAL_PARAPHRASE', 'Giá bao nhiêu / Tiền bao nhiêu phù hợp câu hỏi giá ở mức chữ.'),
}


def resolve_note(identifier, notes):
    found = [value for key, value in notes.items() if identifier.startswith(key)]
    if len(found) != 1:
        raise ValueError(f'Expected exactly one curated note: {identifier}')
    return found[0]


def main():
    require_memory_floor()
    manifest = json.loads((AUDIT / 'AUDIT_COMPLETE.json').read_text('utf-8'))
    if (AUDIT / 'INCOMPLETE').exists():
        raise ValueError('Incomplete audit')
    for name, record in manifest['artifacts'].items():
        if file_hash(AUDIT / name) != record['sha256']:
            raise ValueError(f'Audit artifact changed: {name}')
    names = ['FOCUSED_PAIR_REVIEW.csv', 'MULTI_REFERENCE_REVIEW.csv', 'CONSERVATIVE_REVIEW_QUEUE.csv', 'REVIEW_SUMMARY.json']
    if any((AUDIT / name).exists() for name in names):
        raise FileExistsError('Review exports already exist; preserve them.')
    rows, focused, queue = [], [], []
    stats = {split: Counter() for split in ['train', 'validation']}
    with (AUDIT / 'ALL_PAIRS_REVIEW.jsonl').open(encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i % 500 == 0:
                require_memory_floor()
            r = json.loads(line)
            a = r['full_review']
            reasons = r['review_flags'] + a['flags'] + a['structural_flags']
            if r['target_variants_for_input'] > 1:
                reasons.append('multiple_target_variants_for_canonical_input')
            row = [r['split'], r['id'], r['input_text'], r['target_vi'], r['source_count'], r['source_key_example']]
            if reasons:
                queue.append(row + [' | '.join(dict.fromkeys(reasons))])
                stats[r['split']]['conservative_review_queue'] += 1
            else:
                stats[r['split']]['without_queue_reason'] += 1
            if any(r['id'].startswith(key) for key in PAIR_NOTES):
                status, note = resolve_note(r['id'], PAIR_NOTES)
                focused.append(row + [status, note, 'TEXT_ONLY_NOT_RGB', 'NONE'])
                rows.append(r)
    if len(focused) != len(PAIR_NOTES):
        raise ValueError('Curated pair coverage mismatch')
    group_rows = []
    for g in json.loads((AUDIT / 'MULTI_REFERENCE_GROUPS.json').read_text('utf-8')):
        status, note = resolve_note(g['gloss_group'], GROUP_NOTES)
        group_rows.append([g['split'], g['gloss_group'], ' | '.join(g['pairs'][0]['input_glosses']),
                           g['target_variants'], ' || '.join(x['target_vi'] for x in g['pairs']),
                           status, note, 'TEXT_ONLY_NOT_RGB', 'NONE'])
    if len(group_rows) != len(GROUP_NOTES):
        raise ValueError('Curated group coverage mismatch')
    common = ['split', 'pair_id', 'gloss', 'target_vi_original', 'source_count', 'source_key_example']
    for name, header, values in [
        (names[0], common + ['text_review_status', 'evidence_note', 'verification_level', 'label_action'], focused),
        (names[1], ['split', 'group_hash', 'gloss_example', 'canonical_target_variants', 'targets', 'text_review_status', 'evidence_note', 'verification_level', 'label_action'], group_rows),
        (names[2], common + ['review_reasons'], queue),
    ]:
        with (AUDIT / name).open('x', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(values)
    summary = {
        'status': 'ALL_PAIRS_AUTOMATICALLY_AUDITED_BOUNDED_TEXT_REVIEW_COMPLETE',
        'audited_pairs': manifest['all_pairs_covered'], 'source_rows': manifest['source_rows_covered'],
        'conservative_counts': stats, 'focused_pairs_text_reviewed': len(focused),
        'focused_verdict_counts': Counter(row[-4] for row in focused),
        'multi_reference_groups_text_reviewed': len(group_rows),
        'all_pairs_manually_reviewed': False, 'all_pairs_expert_semantic_review': False,
        'rgb_checked': False, 'test_used': False, 'training': False, 'labels_changed': False,
        'audit_manifest_sha256': file_hash(AUDIT / 'AUDIT_COMPLETE.json'),
        'report_generator_sha256': file_hash(Path(__file__)),
        'artifacts': {name: {'bytes': (AUDIT / name).stat().st_size, 'sha256': file_hash(AUDIT / name)} for name in names[:3]},
    }
    (AUDIT / names[3]).write_text(json.dumps(summary, ensure_ascii=False, indent=2), 'utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'artifacts'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
