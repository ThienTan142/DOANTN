"""Read-only corpus diagnostic. No test split, tensors, optimizer, or edits to labels."""
from collections import Counter,defaultdict
from pathlib import Path
from scripts.direct25_package import ROOT
import csv, json, tempfile, re, unicodedata as ud
from scripts.gloss_resplit import check,guard,lines,sha,dump,write_csv,csv_sources,annotation_rows
from scripts.m4_v2_policy import WORD,spell

DEV=ROOT/'04_release'/'development'
OUT=ROOT/'05_oov_review'
PIN='c4686e1dd3e7e1c325a212ccf38a2a978cff76fc4623d84c0e9c0c7eb6e2a262'
SPELL={'buổi hop':'buổi họp','cuổi kì':'cuối kì','gia đinh':'gia đình','rât hay':'rất hay',
       'sự kiện trì':'sự kiên trì','thiều nhi':'thiếu nhi','ô nhiểm':'ô nhiễm','phúng phíng':'phúng phính',
       'trêu trọc':'trêu chọc','lễ phât':'lễ phật'}
VARIANT={'kí':'ký'}
REVIEW={'co không':'có không','tội':'tôi'}
NUM={t:str(i) for i,t in enumerate('không một hai ba bốn năm sáu bảy tám chín mười'.split()) if i}
UNITS={'giờ','ngày','tuần','tháng','năm','phút','đêm','đồng','độ'}
ORD={'thứ 1':'thứ nhất','thứ 2':'thứ hai','thứ 4':'thứ tư'}
TAGS=['Gốc','Sửa chính tả','Thêm kí → ký','Thêm số kèm đơn vị (giả định)']


def norm(x):
    return ' '.join(WORD.sub(spell,ud.normalize('NFC',x).lower()).split())


def unaccent(g):
    return ''.join(c for c in ud.normalize('NFD',g.replace('đ','d')) if ud.category(c)!='Mn')


def number_form(g):
    a,_,b=g.partition(' ')
    return NUM[a]+' '+b if a in NUM and b in UNITS else g


def rule(g,level):
    if level>=1:g=SPELL.get(g,g)
    if level>=2:g=VARIANT.get(g,g)
    if level>=3:g=number_form(g)
    return g


def parts(g,vocab):
    # All exact full-gloss covers. Do not split letters or join words.
    terms=g.split(' ')
    best={len(terms):()}
    for i in reversed(range(len(terms))):
        opts=[]
        for j in range(i+1,len(terms)+1):
            piece=' '.join(terms[i:j])
            if piece in vocab and j in best:
                opts.append((piece,)+best[j])
        if opts:best[i]=min(opts,key=lambda s:(len(s),-min(vocab[w] for w in s),s))
    return best.get(0,())


def inputs():
    guard()
    manifest=DEV/'DIRECT_MANIFEST.json'
    check(sha(manifest)==PIN,'manifest changed')
    m=json.loads(manifest.read_bytes())
    check(not m['test_included'] and set(m['files'])=={'train.jsonl','validation.jsonl','units.json'},'dev only')
    for name,h in m['files'].items():check(sha(DEV/name)==h,'indexes changed')
    train,val=[[ (r['key'],r['sid'],tuple(r['tokens'])) for r in lines(DEV/(s+'.jsonl'))]
               for s in ('train','validation')]
    check((len(train),len(val))==(21778,2722),'counts')
    vocab=Counter(g for _,_,seq in train for g in seq)
    check(set(vocab)==set(json.loads((DEV/'units.json').read_bytes())['gloss_to_id']),'vocabulary')
    miss=Counter(g for _,_,seq in val for g in seq if g not in vocab)
    with (DEV.parent/'remaining_oov.csv').open(encoding='utf-8-sig') as f:
        it=csv.reader(f)
        next(it)
        check(dict(miss)=={g:int(n) for g,n in it} and (len(miss),miss.total())==(723,1591),'OOV')
    return train,val,vocab,miss


def scenarios(train,val):
    summary=[]
    for i,name in enumerate(TAGS):
        guard()
        train_set={tuple(rule(g,i) for g in seq) for _,_,seq in train}
        vocab={g for seq in train_set for g in seq}
        clips=overlap=0
        o=Counter()
        for _,_,seq in val:
            t=tuple(rule(g,i) for g in seq)
            overlap+=t in train_set
            unseen=[g for g in t if g not in vocab]
            o.update(unseen)
            clips+=bool(unseen)
        den=sum(len(seq) for _,_,seq in val)
        summary.append(dict(scenario=name,vocab=len(vocab),oov_types=len(o),oov=o.total(),tokens=den,
                            percent=round(100*o.total()/den,5),oov_clips=clips,full_gloss_overlap_clips=overlap))
    return summary


def review(dest):
    train,val,vocab,miss=inputs()
    summary=scenarios(train,val)
    print(summary,flush=True)
    context=defaultdict(dict)
    by_key={k:(sid,t) for k,sid,t in val if miss.keys() & set(t)}
    # Fetch original sentence text only for dev keys. Never open a test manifest.
    for path in csv_sources():
        for row in annotation_rows(path,{'Sentence_video_path','ID_sentence','Sentence','Sign_sentence'}):
            k='train/'+row['Sentence_video_path']
            if k not in by_key:continue
            sid,seq=by_key.pop(k)
            check(sid==row['ID_sentence'],'bad source join')
            for g in set(seq).intersection(miss):
                context[g][sid]=(row['Sentence'],row['Sign_sentence'])
    check(not by_key and set(context)==set(miss),'reference coverage')
    for g,t in (SPELL|VARIANT).items():
        check(all(re.search(r'(?<!\w)'+re.escape(t)+r'(?!\w)',norm(text)) for text,_ in context[g].values()),g)
    guard()
    counts=defaultdict(Counter)
    sentences=defaultdict(set)
    train_ids=defaultdict(set)
    for _,sid,seq in train:
        for i,t in enumerate(seq):
            train_ids[t].add(sid)
            for j in range(i+2,len(seq)+1):
                k=' '.join(seq[i:j])
                if k in miss:
                    counts[k][seq[i:j]]+=1
                    sentences[k,seq[i:j]].add(sid)
    numbers=defaultdict(list)
    bare=defaultdict(list)
    compressed=defaultdict(list)
    for g in vocab:
        numbers[number_form(g)].append(g)
        bare[unaccent(g)].append(g)
        compressed[re.sub(r'\s','',g)].append(g)
    guard()
    categories=defaultdict(Counter)
    indicators=defaultdict(Counter)
    rows=[]
    candidates=[]
    splits=[]
    hits={}
    for g,n in sorted(miss.items(),key=lambda x:(-x[1],x[0])):
        same=sorted(numbers.get(number_form(g),[]))
        possible=parts(g,vocab)
        observed=counts.get(g,{})
        hints=sorted(bare.get(unaccent(g),[]))
        spaces=compressed.get(re.sub(r'\s','',g),[])
        check(not spaces,'whitespace only match needs review')
        paren=g.split('(')[0].strip() if '(' in g else ''
        if g in SPELL:tag='Chính tả có đối chiếu'
        elif g in VARIANT:tag='Biến thể i/y có đối chiếu'
        elif g in REVIEW:tag='Cần xác minh theo ngữ cảnh'
        elif same:tag='Số kèm đơn vị'
        elif g in ORD:tag='Số thứ tự dễ nhầm ngày'
        elif paren:tag='Chú thích trong ngoặc'
        elif observed:tag='Có chuỗi tách thực trong train'
        elif possible:tag='Chỉ ghép được từ ID train'
        else:tag='Chưa có ánh xạ đủ bằng chứng'
        candidate=(SPELL|VARIANT|REVIEW|ORD).get(g,' / '.join(same))
        flags={'observed':bool(observed),'cover':bool(possible),'parenthesis':bool(paren),
               'main_in_train':paren in vocab,'equal_without_accents':bool(hints),'unit':bool(same),
               'space_only':bool(spaces),'single':len(g.split())==1,'has_digit':any(c.isdigit() for c in g),
               'one_source_sid':len(context[g])==1,'train_lookup_after_fix':g in (SPELL|VARIANT) and candidate in vocab,
               'known_spelling':g in SPELL and candidate in vocab,'context':g in REVIEW,
               'strong_split':len(observed)==1 and len(sentences[g,next(iter(observed))])>=2}
        for t,v in flags.items():
            if v:indicators[t][g]=n
        categories[tag][g]=n
        alt=' / '.join(' | '.join(s) for s in sorted(observed))
        sid=next(iter(context[g]))
        ref,original=context[g][sid]
        rows.append([g,n,len(context[g]),tag,candidate,vocab[candidate] if candidate else '',
                     ' | '.join(possible),alt,sum(observed.values()),' / '.join(hints),', '.join(sorted(context[g])),ref])
        if candidate:
            candidates.append([tag,g,candidate,n,vocab[candidate],len(train_ids[candidate]),
                               ', '.join(sorted(train_ids[candidate])[:4]),sid,original,ref])
        if possible:
            hits[g]=possible
            if observed:
                for seq,c in observed.items():
                    splits.append([g,n,' | '.join(seq),c,len(sentences[g,seq]),len(observed),sid,ref])
    write_csv(dest/'audit_723.csv',['Gloss OOV','Lượt','Mã câu khác nhau','Nhóm ưu tiên','Dạng đối chiếu','Lượt dạng đối chiếu train',
        'Phân đoạn khả thi','Chuỗi liên tiếp trong train','Lượt chuỗi train','Chỉ giống khi bỏ dấu, không gộp','ID câu validation','Ví dụ tiếng Việt'],rows)
    write_csv(dest/'candidates.csv',['Nhóm','Gốc','Đối chiếu','Lượt OOV','Lượt train','Số mã câu train','Ví dụ ID train',
                                     'Mã câu validation','Nhãn gốc','Tiếng Việt gốc'],candidates)
    write_csv(dest/'boundaries.csv',['Gloss','Lượt OOV','Chuỗi train','Lượt khớp train','Mã câu train khác nhau',
                                   'Số cách tách có thật','Mã câu validation','Ví dụ'],sorted(splits,key=lambda r:(-r[4],-r[3])))
    write_csv(dest/'scenarios.csv',list(summary[0]),(list(x.values()) for x in summary))
    # Estimates keep the original denominator, as alternative units are not comparable WER targets.
    report=dict(development=PIN,script=sha(__file__),test_used=False,training=False,source_modified=False,
                scenarios=summary,groups={t:[len(c),c.total()] for t,c in categories.items()},
                flags={t:[len(c),c.total()] for t,c in indicators.items()})
    check(sum(len(c) for c in categories.values())==723 and sum(c.total() for c in categories.values())==1591,'all rows counted')
    for key in ['observed','cover','strong_split']:
        q=indicators[key]
        report['flags'][key].extend([miss.total()-q.total(),sum(any(g in miss and g not in q for g in ts) for _,_,ts in val)])
    report['uncovered_examples']=list((miss-indicators['cover']).most_common(12))
    print(report['groups'],report['flags'],report['uncovered_examples'])
    dump(dest/'results.json',report)


if __name__=='__main__':
    check(not OUT.exists(),'preserve prior audit')
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        d=Path(folder)/'audit'
        d.mkdir()
        review(d)
        d.rename(OUT)
