"""Read-only audit of internal delimiters against both original CSVs, before allocation."""
from collections import Counter,defaultdict
from itertools import zip_longest
from pathlib import Path
import json,re,unicodedata as ud,tempfile
from scripts.gloss_suffix_source import SRC,BASE,verify_source
from scripts.gloss_resplit import (annotation_rows,csv_sources,lines,guard,check,sha,dump,write_csv)
from scripts.gloss_suffix import transform
from scripts.m4_v2_policy import WORD,spell

OUT=BASE/'05_join_audit'
WORD_RUN=re.compile(r'[^\W_]+')
INTERNAL=re.compile(r'(?<=\w)[^\w]+(?=\w)')
MARK=re.compile(r'\w\s*[,?!:;.…]\s*\w')
SAFE_NUMBER=re.compile(r'(?<=\d)\s*[.:,]\s*(?=\d)')


def shape(text):
    """All separators between letters/digits, keyed by character position."""
    x=ud.normalize('NFC',text).lower()
    return [(m.start(),m.group()) for m in INTERNAL.finditer(x)]


def compare(raw,actual):
    fields=raw.split('|')
    if len(fields)>1 and fields[-1].strip().replace('\u200b','').strip()=='.':
        fields.pop()
    if len(fields)!=len(actual):
        return [('boundary_count',0,raw,' | '.join(actual))]
    result=[]
    for i,(a,b) in enumerate(zip(fields,actual),1):
        a=ud.normalize('NFC',a).lower().strip()
        # Match internal separators directly. Trimming head and suffix cannot touch these.
        if shape(a)!=shape(b):
            result.append(('internal_delimiter',i,a,b))
        if WORD_RUN.findall(WORD.sub(spell,a))!=WORD_RUN.findall(b):
            result.append(('word_run',i,a,b))
    return result


def source():
    for p in csv_sources():
        for i,row in enumerate(annotation_rows(p,{'Sign_sentence','Sentence'}),2):
            yield p.name,i,row


def audit(dest):
    guard()
    lock=verify_source()
    controls=[' thịt ,rau','thịt,rau','thịt , rau','thịt , | rau','10% | 2-9 | 4,55.',
              'bạn | muốn gì ?','thú y | Thuý.','đi  về?']
    for x in controls:
        check(not compare(x,transform(x)),'false alarm')
    for x in [' thịt ,rau','thịt rau','thịt|rau','thịt\u200brau']:
        check(compare(x,['thịtrau']),'undetected join')
    stats=Counter()
    errors=[]
    counts=Counter()
    ids=defaultdict(set)
    marks=Counter()
    refs=Counter()
    forms=defaultdict(set)
    examples={}
    for n,((name,i,row),r) in enumerate(zip_longest(source(),lines(SRC/'source.jsonl')),1):
        if n%1000==0:guard()
        raw=row['Sign_sentence']
        check((name,i,raw,row['Sentence'])==(r['src'],r['line'],r['raw'],r['sentence']),'snapshot alignment')
        stats['rows']+=1
        if r['tokens'] is None:
            stats['no_target']+=1
            continue
        stats['valid']+=1
        ts=r['tokens']
        issues=compare(raw,ts)
        if issues:
            stats['rows_with_change']+=1
            errors.extend((name,i,r['sid'],*issue) for issue in issues)
        stats['glosses']+=len(ts)
        stats['zwsp_rows']+=int('\u200b' in raw)
        stats['internal_zwsp']+=len(re.findall(r'\w\u200b+\w',raw))
        stats['thitrau']+=sum('thịtrau' in g for g in ts)
        if r['view']!='front':continue
        stats['front_glosses']+=len(ts)
        text=WORD.sub(spell,ud.normalize('NFC',r['sentence']).lower())
        for g in ts:
            counts[g]+=1
            ids[g].add(r['sid'])
            if MARK.search(g):marks[g]+=1
            if re.search(r'\w\s+\w',g):forms[re.sub(r'\s+','',g)].add(g)
            # Independent signal only. The Vietnamese reference can express a different meaning.
            for term in set(WORD.findall(g)):
                if len(term)<3:continue
                for match in re.finditer(r'(?<!\w)' + r'[\s-]*'.join(map(re.escape,term)) + r'(?!\w)',text):
                    alternative=match.group()
                    if term!=alternative:
                        refs[term,alternative]+=1
                        examples.setdefault((term,alternative),(r['sid'],raw,r['sentence']))
    combos=[(k,a,counts[k],counts[a],', '.join(sorted(ids[k])),', '.join(sorted(ids[a])))
            for k in sorted(forms) if k in counts for a in sorted(forms[k])]
    stats.update(issues=len(errors),variant_pairs=len(combos),internal_marks_types=len(marks),
                 internal_marks_occurrences=marks.total(),reference_variants=len(refs))
    write_csv(dest/'changes.csv',['CSV','Dòng','ID câu','Kiểm tra','Vị trí','Trước','Sau'],errors)
    write_csv(dest/'variants.csv',['Liền','Có khoảng cách','Lượt liền','Lượt cách','ID câu liền','ID câu cách'],combos)
    write_csv(dest/'reference_candidates.csv',['Từ trong gloss','Cách viết ở câu tiếng Việt','Lượt','Ví dụ ID','Gloss gốc','Tiếng Việt'],
              ((a,b,m,*examples[a,b]) for (a,b),m in refs.most_common()))
    write_csv(dest/'internal_marks.csv',['Gloss nguyên dạng sau chuẩn hóa','Lượt chính diện','ID câu','Loại sơ bộ'],
              ((g,c,', '.join(sorted(ids[g])),'Rà ngữ cảnh' if MARK.search(SAFE_NUMBER.sub('',g)) else 'Giữa chữ số')
               for g,c in marks.most_common()))
    write_csv(dest/'controls.csv',['Đầu vào giả lập','Kết quả thực tế'],((t,' | '.join(transform(t))) for t in controls))
    report=dict(source=lock['digest'],code=sha(Path(__file__)),metrics=stats,changed_source=False)
    dump(dest/'check.json',report)
    print(report,combos,refs.most_common(15),errors[:2])


if __name__=='__main__':
    check(not OUT.exists(),'preserve prior report')
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        d=Path(tmp)/'checks'
        d.mkdir()
        audit(d)
        d.rename(OUT)
