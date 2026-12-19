"""Stage 1. Pure CSV -> normalized, unassigned source. Never read prior membership or fitted tables."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from scripts.direct25_package import SOURCE_ROOT
import csv,json,tempfile

from scripts.gloss_resplit import (REV,FIELDS,annotation_rows,csv_sources,base,flags,sequence,
                                    transcript_group,identity,check,guard,write_line,dump,sha)
from scripts.gloss_suffix import transform

BASE=(SOURCE_ROOT / 'DOANTN_GLOSS_SOURCE_FIRST')
SRC=BASE/'01_normalized'
SPLIT=BASE/'02_split'
RELEASE=BASE/'03_release'
POLICIES=['gloss_suffix_source.py','gloss_suffix.py','gloss_compact.py','m4_v2_policy.py']


def now():
    return datetime.now(timezone.utc).isoformat()


def raw_label(text):
    parts=[base(item) for item in text.split('|')]
    if not all(parts):
        return None,['missing_internal' if not any(parts) or not all(parts[1:-1]) else 'empty_edge']
    lexical=transform(text)
    # Original annotation checks remain in force even if a trailing mark would be removed.
    tags=flags(parts,sequence(parts))
    check(len(lexical)==len(parts)-int(len(parts)>1 and parts[-1]=='.'),'gloss boundaries')
    check(lexical==transform('|'.join(lexical)),'normalization instability')
    return lexical,sorted(tags)


def normalize():
    guard()
    check(not SRC.exists(),'existing normalized snapshot retained')
    BASE.mkdir(exist_ok=True,parents=True)
    inputs=csv_sources()
    counts=Counter()
    invalid=Counter()
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        dest=Path(tmp)/'normalized'
        dest.mkdir()
        with (dest/'source.jsonl').open('w',encoding='utf8') as f, \
             (dest/'glosses.csv').open('w',encoding='utf-8-sig',newline='') as preview:
            writer=csv.writer(preview)
            writer.writerow(['Nguồn','Dòng','Góc','Mã câu','Gloss gốc','Sau chuẩn hóa','Cờ kiểm tra'])
            for path in inputs:
                for i,row in enumerate(annotation_rows(path,set(FIELDS)),2):
                    if i%500==0:guard()
                    text=row['Sign_sentence']
                    clean,tags=raw_label(text)
                    view=base(row['view'])
                    counts[view]+=1
                    if clean is None:invalid[view]+=1
                    write_line(f,dict(src=path.name,line=i,view=view,path=row['Sentence_video_path'],
                            sid=row['ID_sentence'],record=[base(row[k]) for k in ('scene','group','ID_video','video_belong_id')],
                            sentence=row['Sentence'],transcript_group=transcript_group(row['Sentence']),
                            src_hash=identity([row[k] for k in FIELDS]),raw=text,tokens=clean,flags=tags))
                    cells=(path.name,i,view,row['ID_sentence'],text,' | '.join(clean or ()),'+'.join(tags))
                    writer.writerow(["'"+x if isinstance(x,str) and x.startswith(('=','+','-','@')) else x for x in cells])
        check(counts==dict(front=28151,left=28151,right=28151),'source coverage')
        lock=dict(stage=1,revision=REV,views=counts,no_target=invalid,assigned=False,vocab_fitted=False,
                  sources={p.name:sha(p) for p in inputs},rules={n:sha('scripts/'+n) for n in POLICIES},
                  digest=sha(dest/'source.jsonl'),preview=sha(dest/'glosses.csv'),finished=now())
        dump(dest/'SOURCE_LOCK.json',lock)
        dest.rename(SRC)
        print('NORMALIZED_ONLY',counts,invalid,lock['digest'],flush=True)


def verify_source():
    lock=json.loads((SRC/'SOURCE_LOCK.json').read_bytes())
    check(lock['digest']==sha(SRC/'source.jsonl') and not lock['assigned'] and not lock['vocab_fitted'],'source lock')
    check(lock['rules']=={n:sha('scripts/'+n) for n in POLICIES},'normalization policy change')
    check(lock['sources']=={p.name:sha(p) for p in csv_sources()},'CSV change')
    return lock


if __name__=='__main__':
    normalize()
