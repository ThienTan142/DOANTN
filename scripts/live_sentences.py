"""Build private exact-match G2T from the verified ModelV1 training keys only."""
import json,sqlite3,unicodedata
from pathlib import Path
from collections import Counter,defaultdict
from m4.data import guard,sha,identity
from scripts.m4_v2_policy import sequence,transcript_group
from scripts.m4_v2_reader import read_manifest
from scripts.build_splits import FIELDS

BASE=Path('.state/m4_v21_dedup/release/development')
SOURCE=Path('data/derived/gloss_to_text/source_links_20261211/selected_source_index.sqlite3')
PRIOR=Path('.state/web/train_lookup_stage/static/train-index.mjs')
OUT=Path('.state/live_sentences.json')
TRAIN='9afc26fa0cbb032d75e1c13700ab0ba8904888a1092753c017a524a456349fa2'

def build():
    guard(768)
    if sha(BASE/'train.jsonl')!=TRAIN:raise ValueError('Training index changed')
    old=json.loads(PRIOR.read_text(encoding='utf-8-sig').strip().removeprefix('export default ').rstrip(';'))
    approved=set()
    for tokens,status,choices,*_ in old:
        if status=='unique' and len(choices)==1:
            approved.add((sequence(tokens),choices[0]))
    db=sqlite3.connect(SOURCE.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    gloss=defaultdict(set)
    counts=Counter()
    absent=set()
    total=Counter()
    for i,r in enumerate(read_manifest(BASE,'train')):
        if i%500==0:guard()
        k=tuple(r['tokens'])
        src=r['key'].removeprefix('train/')
        rows=db.execute('SELECT row_json FROM originals WHERE source_key=? AND source_file=?',(src,r['src'])).fetchall()
        total[k]+=1
        if len(rows)!=1:
            absent.add(k);counts['missing']+=1;continue
        a=json.loads(rows[0][0])
        if identity([a[f] for f in FIELDS])!=r['src_hash'] or sequence(a['Sign_sentence'])!=k:
            raise ValueError('Unverified source row '+str(i))
        text=unicodedata.normalize('NFC',a['Sentence'].strip())
        coarse=transcript_group(text)
        if (identity(coarse) if coarse else '')!=r['transcript_hash']:raise ValueError('Transcript mismatch')
        if not coarse:absent.add(k);counts['blank']+=1;continue
        gloss[k].add(text)
        counts['verified']+=1
    db.close()
    output=[]
    for k in total:
        choices=sorted(gloss[k])
        state='missing' if k in absent else 'ambiguous' if len(choices)>1 else 'approved' if (k,choices[0]) in approved else 'review'
        counts['groups_'+state]+=1
        counts['clips_'+state]+=total[k]
        output.append([k,state,choices if state!='missing' else []])
    if sum(total.values())!=21765:raise ValueError('Wrong sample count')
    data=dict(train_hash=TRAIN,counts=counts,entries=output)
    tmp=OUT.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    tmp.replace(OUT)
    print(len(total),counts)
if __name__=='__main__':build()
