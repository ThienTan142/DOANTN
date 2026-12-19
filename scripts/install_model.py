"""Stage only the verified E22 bundle and the new train-only sentence table."""
from pathlib import Path
import json, shutil, csv, tempfile, unicodedata
from collections import Counter,defaultdict
from m4.selected import MODEL, FILES, TRAIN, verify
from m4.data import guard, sha, check
from scripts.gloss_suffix import transform
from scripts.direct25_package import INDEX, OUT

ROOT=Path(__file__).resolve().parents[1]
from scripts.gloss_resplit import csv_sources
REVIEW=ROOT/'.state/web/train_lookup_stage/static/train-index.mjs'

def sentence_index():
    guard(768)
    check(sha(INDEX/'train.jsonl')==TRAIN,'Incorrect train split')
    reviews=json.loads(REVIEW.read_text(encoding='utf-8-sig').strip().removeprefix('export default ').rstrip(';'))
    approved=set()
    for words,state,choices,*_ in reviews:
        if state=='unique' and len(choices)==1:
            try: approved.add((transform('|'.join(words)),choices[0]))
            except ValueError: continue
    del reviews
    texts=defaultdict(set)
    missing=set()
    counts=Counter()
    total=Counter()
    # Filter by the first field in bytes. Never decode a sentence outside the pinned training keys.
    with (INDEX/'train.jsonl').open(encoding='utf8') as f:
        wanted={r['key'].removeprefix('train/').encode():(r['sid'],tuple(r['tokens']))
                for r in map(json.loads,f) if r['split']=='train'}
    check(len(wanted)==21778,'Train key count')
    seen=set()
    for path in csv_sources():
        with path.open('rb') as f:
            fields=next(csv.reader([next(f).decode('utf-8-sig')]))
            check(fields[0]=='Sentence_video_path','CSV layout')
            for i,line in enumerate(f):
                if i%500==0:guard()
                key=line.partition(b',')[0].strip(b'"')
                if key not in wanted:continue
                check(key not in seen,'Duplicate source')
                seen.add(key)
                sid,words=wanted[key]
                src=dict(zip(fields,next(csv.reader([line.decode('utf8')],strict=True)),strict=True))
                text=unicodedata.normalize('NFC',src['Sentence'].strip())
                check(src['Sentence_video_path'].encode()==key and src['ID_sentence']==sid
                      and transform(src['Sign_sentence'])==words,'Invalid sentence lineage')
                total[words]+=1
                if not text:missing.add(words);continue
                texts[words].add(text)
                counts['verified']+=1
    check(sum(total.values())==21778,'Training count')
    entries=[]
    for words,n in sorted(total.items()):
        choices=sorted(texts[words])
        state=('missing' if words in missing else 'ambiguous' if len(choices)>1
               else 'approved' if (words,choices[0]) in approved else 'review')
        counts['groups_'+state]+=1
        counts['clips_'+state]+=n
        entries.append([words,state,[] if state=='missing' else choices])
    return dict(train_hash=TRAIN,counts=counts,entries=entries)

def install():
    guard(768)
    src=OUT/'Results_V1/DirectGloss'
    MODEL.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as tmp:
        stage=Path(tmp)/'model'
        stage.mkdir()
        for name in FILES:shutil.copyfile(src/('best.pt' if name=='model.pt' else name),stage/name)
        verify(stage)
        data=sentence_index()
        s=stage/'sentences.json'
        s.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf8')
        (stage/'model.sha256').write_text(FILES['model.pt']+'  model.pt\n',encoding='ascii')
        check(sha(s)=='86af054297f13f5b2c11209567152945d45507f9c56e8ac890b7783d60015d07','Unverified lookup')
        if not MODEL.exists():stage.rename(MODEL)
        else:
            verify(MODEL)
            check(sha(s)==sha(MODEL/'sentences.json'),'Unexpected previous sentence lookup')
        print('model E22',sha(MODEL/'sentences.json'),data['counts'])

if __name__=='__main__':install()
