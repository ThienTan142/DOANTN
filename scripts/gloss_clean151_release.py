"""Direct vocabulary from retained training rows only, clean-151 version."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import tempfile,zipfile,hashlib,gc,json,csv
from scripts.gloss_clean151 import ROOT,PART,CLEAN,verify,reject_list,ORIGINAL,now
from scripts.gloss_clean151_arrays import DATA
from scripts.gloss_resplit import guard,check,lines,ROLES,contexts,sha,write_line,write_csv,dump,required
from scripts.gloss_loader import prepare_suffix
from scripts.gloss_suffix import NAME

FINAL=ROOT/'04_release'
ZIP='CLEAN151_TRAIN_VAL_INDEX_PRIVATE.zip'


def build(dest):
    guard()
    lock=verify()
    bad=reject_list()
    with (CLEAN/'removed.csv').open(encoding='utf-8-sig') as f:
        blocked={r['Mã câu'] for r in csv.DictReader(f)}
    arrays=json.loads((DATA/'arrays.json').read_bytes())
    check(arrays['split']==lock['assigned'] and arrays['positions']==sha(DATA/'positions.jsonl'),'wrong arrays')
    old={r['key']:r['sid'] for r in lines(ORIGINAL/'02_split'/'assigned.jsonl')}
    src=PART/'assigned.jsonl'
    freq,ctx=Counter(),Counter()
    for r in lines(src):
        t=r['tokens']
        check(not bad.intersection(t) and r['sid'] not in blocked and old.pop(r['key'])==r['sid'],'unwanted sentence')
        if r['split']=='train':
            freq.update(t)
            ctx.update(contexts(t))
    check(len(old)==8 and set(old.values())=={'84','3394','10114'},'unexpected exclusions')
    ids={g:i for i,g in enumerate(sorted(freq),1)}
    positions={k:rest for k,*rest in lines(DATA/'positions.jsonl')}
    dev,seal=dest/'development',dest/'sealed'
    dev.mkdir()
    seal.mkdir()
    missed,counts=Counter(),Counter()
    with ExitStack() as stack:
        files={s:stack.enter_context(((seal if s=='test' else dev)/(s+'.jsonl')).open('w',encoding='utf8')) for s in ROLES}
        for i,r in enumerate(lines(src)):
            if i%500==0:guard()
            p,fn,o,n,h=positions.pop(r['key'])
            seq=r['tokens']
            check((p,n,h)==(r['split'],r['frames'],r['sha']) and required(seq)<=n and fn in arrays['shards'][p],'layout')
            row={k:r[k] for k in ('key','sid','split','component','sha','frames','tokens')}
            row.update(file=fn,offset=o,fps=30)
            if p=='train':
                row.update(target_ids=[ids[g] for g in seq],weight=sum(round(1e9*ctx[t]**-.5) for t in contexts(seq))/(1e9*len(seq)))
            if p=='validation':missed.update(g for g in seq if g not in ids)
            counts[p]+=1
            write_line(files[p],row)
    check(not positions and counts==lock['counts'],'all slices')
    del positions,ctx
    gc.collect()
    dump(dev/'units.json',dict(blank_id=0,gloss_to_id=ids,train_sha256=sha(dev/'train.jsonl')))
    payload={f:sha(dev/f) for f in ('units.json','train.jsonl','validation.jsonl')}
    dump(dev/'DIRECT_MANIFEST.json',dict(name=NAME,revision='CLEAN151',classes=1+len(ids),blank=0,
         split=lock['assigned'],source_lock=lock['source_lock'],files=payload,test_included=False,
         counts={s:counts[s] for s in ('train','validation')},shards={**arrays['shards']['train'],**arrays['shards']['validation']}))
    dg=sha(dev/'DIRECT_MANIFEST.json')
    dump(seal/'HOLDOUT_MANIFEST.json',dict(name=NAME,revision='CLEAN151',split=lock['assigned'],count=counts['test'],
         index=sha(seal/'test.jsonl'),shards=arrays['shards']['test'],development=dg))
    write_csv(dest/'train_vocabulary.csv',['ID','Gloss','Lượt train'],((i,g,freq[g]) for g,i in ids.items()))
    write_csv(dest/'remaining_oov.csv',['Gloss','Lượt validation'],missed.most_common())
    print('checking',counts,len(freq),missed.total(),flush=True)
    folder=DATA/'development'/'shards'
    *parts,stats=prepare_suffix(dev,dg,folder,verify_shards=True)
    del parts
    check(stats['oov']==missed.total(),'OOV reconciliation')
    payload['DIRECT_MANIFEST.json']=dg
    with zipfile.ZipFile(dest/ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for f in payload:z.write(dev/f,f)
    with zipfile.ZipFile(dest/ZIP) as z:
        check(z.testzip() is None and {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}==payload,'archive')
    result=dict(code=sha(__file__),finished=now(),development=dg,holdout=sha(seal/'HOLDOUT_MANIFEST.json'),
                archive=sha(dest/ZIP),shards=str(folder),stats=stats,counts=counts,additional_removed=Counter(old.values()),
                oov_percent=100*missed.total()/stats['validation_tokens'],oov_types=len(missed),
                evaluation_performed=False,optimizer_updates=0)
    dump(dest/'READY.json',result)
    print(result)


if __name__=='__main__':
    check(not FINAL.exists(),'preserve previous release')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage=Path(tmp)/'release'
        stage.mkdir()
        build(stage)
        stage.rename(FINAL)
