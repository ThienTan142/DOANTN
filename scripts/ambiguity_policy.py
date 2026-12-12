"""Reviewed language decisions. Only hashes and editorial notes live in Git.
Keys cover ordered glosses and all sorted (sentence, train row count) pairs.
An unfamiliar group, changed count or tied majority is never resolved by chance.
"""
import csv
import hashlib
import json
from collections import Counter

# id, group SHA-256, category, action, explanation
DECISIONS = [
    ('G01','5ecc68f2b7ffad4dbe419c6b96592a2200f9b9f6c572a88a61b505b33764f304',
     'Vai giao tiếp','manual','Chưa rõ ai vui khi gặp ai. Một cách diễn đạt còn thêm lời đáp và mức độ cảm xúc.'),
    ('G02','78132d55126b8fd330ce86a5460d4deab520fba46f1830d52123d0bc9329d1e2',
     'Thời và thể','manual','Cần ngữ cảnh để phân biệt hành động đang diễn ra với hành động đã xảy ra.'),
    ('G03','0fd04dd351b2b6332c75a3616759ea0f7d9ce3045fddf3f8554a920598e0c876',
     'Thời và thể','manual','Đang đọc và vừa đọc xong là hai thời điểm khác nhau.'),
    ('G04','0c49a10147e29024af35bca23af3f4643028494a559ebc09e88747aa6e676d80',
     'Dấu kết câu','frequent','Hai lời chúc khác dấu kết câu. Ưu tiên bản phổ biến hơn.'),
    ('G05','6c6d05d903fd9ec4063b6d83659859033df3db9131794220f9b7a888e783d0bb',
     'Tiểu từ hội thoại','frequent','Hai cách đều hỏi về thời điểm. Ưu tiên bản phổ biến hơn.'),
    ('G06','0ecb05199dedcf21bc780c62f2b10e534ebb6bbe0eac8976c825a746b18167cb',
     'Cấu trúc câu hỏi','neutral','Hai cách hỏi bước tiếp theo xuất hiện ngang nhau. Chọn câu đầy đủ có từ “là”.'),
    ('G07','9e3b4fbde207ba4645115fd2c7518c6f58da4c0838db2f63ecd02502531158f7',
     'Mức độ cảm thán','neutral','Chọn câu không thêm từ nhấn mạnh “quá” vì gloss chưa thể hiện rõ mức độ.'),
    ('G08','4d01f5e2034a555c5d0fd0ed7ad8ef1ddfd63a345e0a302f634bae3df2d7c826',
     'Mục đích câu hỏi','manual','Hỏi nội dung vấn đề khác với hỏi có vấn đề hay không hoặc thể hiện sự ngạc nhiên.'),
    ('G09','65063c44b5bea78641bf327580984c8c935f47c97eebb5c60088b0b7e474e454',
     'Cách hỏi sự việc','frequent','Hai cách cùng hỏi chuyện gì đang xảy ra. Ưu tiên bản phổ biến hơn.'),
    ('G10','bab989b139c9e175708c5a5a1fd8c62eaeea0791658805f38ae1b8d6d238a27c',
     'Chính tả','frequent','Cùng nội dung, chỉ khác viết hoa và dấu chấm. Ưu tiên bản phổ biến hơn.'),
]
RULES = {digest:(gid,category,action,note) for gid,digest,category,action,note in DECISIONS}
NEUTRAL = {'G06':'c8fe1297afcb75d0', 'G07':'9c31a10d651186e4'}
LABELS={'manual':'Chọn thủ công','frequent':'Ưu tiên tần suất','neutral':'Câu gốc trung tính'}

def resolve(tokens, counts):
    raw=json.dumps([list(tokens),sorted(counts.items())],ensure_ascii=False,separators=(',',':'))
    digest=hashlib.sha256(raw.encode('utf8')).hexdigest()
    gid,category,action,note=RULES.get(digest, ('unknown','Chưa duyệt','manual','Chưa có quyết định cho nhóm này.'))
    selected=None
    if action=='frequent':
        winners=[s for s,n in counts.items() if n==max(counts.values())]
        if len(winners)==1: selected=winners[0]
    elif action=='neutral':
        winners=[s for s in counts if hashlib.sha256(s.encode('utf8')).hexdigest().startswith(NEUTRAL[gid])]
        if len(winners)==1: selected=winners[0]
    if selected is None: action='manual'
    return dict(group=gid,category=category,action=action,note=note,selected=selected)

def write_report(folder,review):
    rows=Counter()
    groups=Counter()
    lines=['# Rà soát các chuỗi gloss có nhiều câu tiếng Việt','',
        'Đối chiếu theo toàn bộ chuỗi gloss train, có phân biệt hoa thường, dấu câu và ranh giới ký hiệu. Số trong ngoặc là số dòng train, có thể gồm nhiều bản ghi của cùng một câu. Tần suất không phải độ tin cậy của mô hình.',
        '', 'Phân loại dựa trên văn bản. Chưa đối chiếu với video hay chuyên gia VSL. Lựa chọn tự động chỉ dùng câu có trong tập train. Người dùng vẫn có thể đổi cách đọc trong mục Chỉnh câu.',
        '', '| Nhóm | Gloss | Câu gốc (số dòng) | Phân loại | Cách đọc | Căn cứ |',
        '|---|---|---|---|---|---|']
    with (folder/'AMBIGUITY_REVIEW.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['Nhóm','Gloss','Câu gốc','Số dòng train','Phân loại','Xử lý','Được chọn tự động','Căn cứ'])
        for tokens,(d,counts) in sorted(review.items(),key=lambda p:p[1][0]['group']):
            rows[d['action']]+=sum(counts.values())
            groups[d['action']]+=1
            gloss=' → '.join(tokens)
            for y,n in sorted(counts.items()):
                w.writerow([d['group'],gloss,y,n,d['category'],LABELS[d['action']],y==d['selected'],d['note']])
            choices='<br>'.join(f'{y} ({n})' for y,n in sorted(counts.items()))
            lines.append(' | '.join(['',d['group'],gloss,choices,d['category'],d['selected'] or 'Chọn thủ công',d['note'],'']))
    lines+=['','## Tổng hợp','']+[f'- {LABELS[k]} gồm {groups[k]} nhóm, {rows[k]} dòng train.' for k in LABELS]
    lines+=['','Đây là độ bao phủ của bộ chọn câu trên gloss chuẩn. Nếu mô hình nhận diện sai nhưng vô tình khớp với chuỗi khác, câu đọc có thể vẫn sai. Không dùng số này thay cho WER.']
    (folder/'AMBIGUITY_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return dict(groups=groups,rows=rows)
