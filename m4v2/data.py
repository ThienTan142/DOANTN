"""V2 is a signed-by-digest index over the original train/validation shards only."""
from m4.data import (guard, ram, sha, identity, check, dump, np, stage, MANIFEST)
from scripts.m4_v2_reader import read_manifest, raw137, ctc_ids
import json, hashlib, zipfile, shutil, math
from pathlib import Path
from .codec import decode, INVALID

V2_SHA = '403a2293cc1aa8582a12674b2156bee117e033693bffc3100c945d8e0d4c8f88'
ZIP_SHA = '415bcb6336d3deb51db3e826568c03d5236ca001e59b7b15f1a6ebe0dbcce862'
ZIP_NAME = 'DOANTN_V21_TRAIN_VAL_PRIVATE.zip'
NEEDED = ('train.jsonl','validation.jsonl','train_weights.jsonl','units.json','bpe_2048.json')


def load_raw(r,shards):
    return raw137(shards,r)


def stage_index(inp, dest):
    guard()
    found = list(inp.rglob('V21_MANIFEST.json'))
    zips = list(inp.rglob(ZIP_NAME))
    check(len(found)+len(zips)==1, 'Attach exactly one V2 train/validation index')
    dest.mkdir(parents=True,exist_ok=True)
    if zips:
        check(sha(zips[0])==ZIP_SHA,'wrong V2 ZIP')
        with zipfile.ZipFile(zips[0]) as archive:
            for name in (*NEEDED,'V21_MANIFEST.json'):
                with archive.open(name) as src, (dest/name).open('wb') as dst:
                    shutil.copyfileobj(src,dst)
    else:
        dest=found[0].parent
    verify_index(dest)
    return dest


def verify_index(root):
    p=root/'V21_MANIFEST.json'
    check(sha(p)==V2_SHA,'V2 manifest identity')
    meta=json.loads(p.read_bytes())
    check(meta['requires_private_manifest']==MANIFEST and not meta['test_included'],'source identity')
    for name in NEEDED:
        check(sha(root/name)==meta['files'][name], 'wrong development input '+name)
    return meta


def prepare(shards,root,out):
    guard()
    meta=verify_index(root)
    u=json.loads((root/'units.json').read_bytes())
    check(u['blank_id']==0 and u['train_sha256']==meta['files']['train.jsonl'],'training only units')
    table=u['bpe_to_id']
    vocab=sorted(table,key=table.get)
    tokenizer=json.loads((root/'bpe_2048.json').read_bytes())['model']
    check(tokenizer['type']=='BPE' and len(tokenizer['vocab'])==2048 and set(vocab)<=set(tokenizer['vocab']),'tokenizer')
    check(sorted(table.values())==list(range(1,2021)) and all('▁' not in p[1:] for p in vocab),'piece table')
    with (root/'train_weights.jsonl').open(encoding='utf8') as f:
        weights=dict(json.loads(line) for line in f)
    check(len(weights)==21765,'context weights')
    rec={'train':[], 'validation':[]}
    forbidden=['05ab87956a9bb148780213bce4af00129445164b359119dcce9a1e6ec5d2e78b', 'd61353998f22bb6ababab0dc943757b0aca0186d30a4bd077fd46a7bf719ed88']
    hashes=set()
    keys=set()
    seen=set()
    total_frames=0
    min_slack=None
    for part,rows in rec.items():
        for r in read_manifest(root,part):
            if len(rows)%100==0: guard()
            key=r['key']
            check(key not in keys and r['state']=='eligible' and r['tokens'] and r['component'],'duplicate/ineligible')
            check(hashlib.sha256(key.encode()).hexdigest() not in forbidden and r['sha'] not in hashes,'quarantine or duplicate')
            check(r['fps']==30 and sorted(r)==meta['field_names'],'V21 schema')
            hashes.add(r['sha'])
            keys.add(key)
            x=load_raw(r,shards)
            check(np.isfinite(x).all(),'nonfinite raw137')
            total_frames+=len(x)
            row={k:r[k] for k in ('key','split','file','frames','offset','sha','component','sid')}
            row['tokens']=tuple(r['tokens'])
            if part=='train':
                ids=ctc_ids(r,u,'bpe2048')
                seen.update(ids)
                check(decode(ids,vocab)==r['tokens'],'BPE round trip')
                slack=len(x)-len(ids)-sum(a==b for a,b in zip(ids,ids[1:]))
                check(slack>=0,'CTC infeasible '+key)
                min_slack=slack if min_slack is None else min(min_slack,slack)
                w=weights.pop(key)
                check(math.isfinite(w) and w>0,'weight')
                row.update(target_ids=ids,weight=w)
            rows.append(row)
            if len(rows)%2500==0: print('V2 RAW137 PASS',part,len(rows),flush=True)
        check(len(rows)==meta[part],part+' coverage')
    train,val=rec.values()
    check(not weights and seen==set(table.values()),'BPE coverage')
    for field in ('component','sid','sha','tokens','key'):
        check(not {r[field] for r in train}&{r[field] for r in val},'split leakage '+field)
    glosses={t for r in train for t in r['tokens']}
    check(glosses==set(u['gloss_to_id'])==set(u['train_pieces']) and INVALID not in glosses,'train vocabulary')
    stats=dict(train=len(train),validation=len(val),train_tokens=sum(len(r['tokens']) for r in train),
               train_pieces=sum(len(r['target_ids']) for r in train),validation_tokens=sum(len(r['tokens']) for r in val),
               oov=sum(t not in glosses for r in val for t in r['tokens']),
               oov_clips=sum(any(t not in glosses for t in r['tokens']) for r in val),
               glosses=len(glosses),frames=total_frames,min_ctc_slack=min_slack,classes=len(vocab)+1,
               tokenizer=2048,blank=0,test_used=False,source=MANIFEST,index=V2_SHA,units=meta['files']['units.json'])
    check([stats[k] for k in ('train','validation','train_tokens','train_pieces','validation_tokens','oov','oov_clips','glosses')]
          ==[21765,2721,112870,195370,14027,1810,1249,9592],'dataset totals')
    stats['fingerprint']=identity(stats)
    out.mkdir(parents=True,exist_ok=True)
    dump(out/'dataset.json',stats)
    dump(out/'vocab.json',vocab)
    print('M4_V21_DATA_PASS',stats,flush=True)
    return train,val,vocab,stats
