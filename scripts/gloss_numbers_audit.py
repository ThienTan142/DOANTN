"""Metadata diagnostics, Private. No automatic number substitutions."""
from scripts.gloss_conflicts import HERE, group, allocation
from scripts.gloss_resplit import DEV, AUD, lines, write_csv, json, dump, check
import re
from collections import Counter, defaultdict

D='không một hai ba bốn năm sáu bảy tám chín'.split()
LEX=set(D+'tư lăm bẩy mốt mười mươi chục trăm nghìn ngàn triệu tỉ tỷ vạn linh lẻ nửa rưỡi đôi phần phẩy chẵn vài dăm chục tá trăm chục chục thứ cặp gấp kép đơn hàng'.split())
def read_num(n):
    if n<10:return D[n]
    if n<100:
        a,b=divmod(n,10)
        lead='mười' if a==1 else D[a]+' mươi'
        return lead+(' '+('lăm' if b==5 else 'mốt' if b==1 and a>1 else D[b]) if b else '')
    for base,w in [(10**9,'tỷ'),(10**6,'triệu'),(1000,'nghìn'),(100,'trăm')]:
        if n>=base:
            a,b=divmod(n,base)
            return read_num(a)+' '+w+('' if not b else (' lẻ ' if base==100 and b<10 else ' ')+read_num(b))

def expand(g):
    # Digit strings inside IDs, times, decimals, initial zero, etc. are not cardinal equivalents.
    if re.search(r'\d[.,:/-]\s*\d|\d\s+\d|(?<!\d)0\d|[^\W\d_]\d|\d[^\W\d_]',g):return g
    return re.sub(r'\b[0-9]+\b',lambda m:read_num(int(m[0])),g)

def classify(g):
    tags=[]
    for label,rx in [('mã/định danh',r'\d{5,}|\d-\d|(?:phòng|mã|đường số|kênh|chuyến bay|số|cỡ|lớp|tầng)\b|[a-z]\d'),
                     ('ngày/giờ/thời lượng',r'\b(?:năm|phút|giây|giờ|ngày|tháng|tuần|tiếng|thứ)\b|\d+h|\d:\d'),
                     ('tiền',r'\b(?:đồng|đ|đô|xu|usd)\b|\dđ'),
                     ('đo lường/phần',r'\d[.,]\d|[/°%]|\b(?:phần trăm|nửa|rưỡi|mét|cân|độ|ký)\b|(?:kg|cm|dm|km|ml)\b'),
                     ('thứ tự',r'\bthứ\b'),
                     ('cần xét đa nghĩa',r'\b(?:năm|chín|ba|không|một|tư|đôi|linh|lẻ|tỷ|tỉ|triệu|mốt|phần)\b')]:
        if re.search(rx,g):tags.append(label)
    return ', '.join(tags) or 'ứng viên số'

def audit():
    allocation()
    ids=json.loads((DEV/'units.json').read_bytes())['gloss_to_id']
    c=defaultdict(Counter)
    literal=defaultdict(list)
    ex={}
    contexts=defaultdict(set)
    wordcontext=defaultdict(set)
    inventory=Counter()
    digit=Counter()
    rows=[]
    exact=Counter()
    for r in lines(AUD/'assigned.jsonl'):
        role=r['split']
        seq=r['tokens']
        literal[r['sentence']].append((role,r['sha'],tuple(seq),r['frames']))
        c[role].update(seq)
        hasnum=False
        for i,g in enumerate(seq):
            dg=bool(re.search(r'\d',g))
            word=bool(set(re.findall(r'\w+',g))&LEX)
            if not (dg or word):continue
            hasnum=True
            inventory[g]+=1
            if dg:digit[g]+=1
            contexts[g].add(r['sid'])
            if role!='test':
                ex.setdefault(g,(r['sentence'],group(seq)))
                if g!='không':
                    wordcontext[g].add((tuple(seq[:i]),tuple(seq[i+1:])))
            rows.append([role,r['sid'],r['key'],i+1,g,group(seq),r['sentence'],classify(g)])
        if hasnum:exact['broad_clips']+=1
    for rr in literal.values():
        if len(rr)<2:continue
        exact['repeated_sentences']+=1
        exact['repeated_clips']+=len(rr)
        for i,(_,h,g,n) in enumerate(rr):
            for _,h2,g2,n2 in rr[:i]:
                exact['pairs']+=1
                exact['identical_sha']+=int(h==h2)
                exact['different_frames']+=int(n!=n2)
                exact['different_gloss']+=int(g!=g2)
    write_csv(HERE/'numeric_contexts_private.csv',['Tập','Mã câu','Mã clip','Vị trí từ 1','Gloss','Chuỗi','Câu','Cờ tra cứu, không phải kết luận'],rows)
    write_csv(HERE/'numeric_inventory.csv',['Gloss','ID train','Train','Validation','Test','Số mã câu','Cờ tra cứu','Ví dụ ngoài test','Chuỗi ví dụ'],
              ([g,ids.get(g,''),c['train'][g],c['validation'][g],c['test'][g],len(contexts[g]),classify(g),*ex.get(g,('',''))] for g in sorted(inventory)))
    allpairs=[]
    for g in sorted(digit):
        variants={expand(g)}
        if 'nghìn' in expand(g):variants.add(expand(g).replace('nghìn','ngàn'))
        if 'mươi bốn' in expand(g):variants.add(expand(g).replace('mươi bốn','mươi tư'))
        if g=='thứ 4':variants.add('thứ tư')
        if g=='tháng 4':variants.add('tháng tư')
        for h in sorted(variants):
            if h==g or h not in inventory:continue
            allpairs.append([g,h,ids.get(g,''),ids.get(h,''),c['train'][g],c['train'][h],c['validation'][g],c['validation'][h],
                             len(wordcontext[g]&wordcontext[h]),classify(h),ex.get(g,('',''))[0],ex.get(h,('',''))[0]])
    write_csv(HERE/'numeric_pairs.csv',['Dạng số','Dạng chữ','ID số','ID chữ','Train số','Train chữ','Val số','Val chữ','Khung gloss giống nhau ngoài test','Cần rà','Ví dụ số','Ví dụ chữ'],allpairs)
    standalone=[]
    for n in sorted({int(x) for x in digit if x.isdigit()}|set(range(11))):
        x=str(n);w=read_num(n)
        standalone.append([x,w,ids.get(x,''),ids.get(w,''),c['train'][x],c['train'][w],c['validation'][x],c['validation'][w],c['test'][x],c['test'][w]])
    write_csv(HERE/'numeric_standalone.csv',['Số','Cách đọc giả định theo số đếm','ID số','ID chữ','Train số','Train chữ','Val số','Val chữ','Test số','Test chữ'],standalone)
    trainpairs=[x for x in allpairs if x[2] and x[3]]
    check(all(x[2]!=x[3] for x in trainpairs),'unexpected duplicate ID')
    report=dict(exact,labels_with_digits=len(digit),digit_occurrences=sum(digit.values()),
       digit_types_train=sum(x in ids for x in digit),labels_digits_only=sum(x.isdigit() for x in digit),
       broad_candidates=len(inventory),number_pairs=len(allpairs),pairs_both_train=len(trainpairs),
       pairs_both_train_pure=[x[0] for x in trainpairs if x[0].isdigit()],
       same_context_outside_test=sum(x[8] for x in allpairs))
    print(report)
    dump(HERE/'numeric_summary.json',report)
if __name__=='__main__':audit()
