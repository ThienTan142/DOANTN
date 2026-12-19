"""Rebuild the final-punctuation-only overlay from raw Sign_sentence. Preserve all interior boundaries."""
from collections import Counter, defaultdict
from pathlib import Path
from scripts.direct25_package import SOURCE_ROOT
from itertools import zip_longest
import json, re, tempfile, unicodedata, zipfile
from scripts.m4_v2_policy import WORD, spell
from scripts.gloss_resplit import OUT, AUD, DEV, SEALED, ROLES, check, guard, sha, dump, lines, write_csv, write_line, required, contexts
from scripts.gloss_loader import prepare_end

DEST=(SOURCE_ROOT / 'DOANTN_GLOSS_END_80_10_10')
NAME='DIRECT_END_801010_R1'
DIGEST='069b6ddb2d4c723c27a1ca5935c18a9c3b306a029bbf52197b60c3ed660980de'


def transform(raw):
    # Start before the previous punctuation pass. Keep pre-existing character normalization.
    ts = [WORD.sub(spell, unicodedata.normalize('NFC', w).lower().replace('\u200b','').strip())
          for w in raw.split('|')]
    check(all(ts), 'empty source gloss')
    # A detached punctuation-only field is not a lexical gloss.
    if ts[-1]=='.' and len(ts)>1:
        ts.pop()
    else:
        ts[-1]=re.sub(r'(?:[.?!]\s*)+\Z','',ts[-1]).rstrip()
    check(all(ts), 'empty result')
    return tuple(ts)


def source_rows(s):
    check(s in ROLES,'unknown split')
    return lines((SEALED if s=='test' else DEV)/(s+'.jsonl'))


def write_overlay(stage, *, transform=transform, version=NAME, loader=prepare_end,
                  source_rows=source_rows, archive_name='END_TRAIN_VAL_INDEX_PRIVATE.zip',
                  compared_to=DIGEST):
    dev,seal,audit=[stage/n for n in ('development','sealed','audit_private')]
    for d in (dev,seal,audit):d.mkdir()
    ready=json.loads((OUT/'READY.json').read_bytes())
    check(sha(DEV/'DIRECT_MANIFEST.json')==ready['development']==DIGEST,'wrong release')
    check(sha(SEALED/'HOLDOUT_MANIFEST.json')==ready['holdout'],'sealed manifest')
    m=json.loads((DEV/'DIRECT_MANIFEST.json').read_bytes())
    h=json.loads((SEALED/'HOLDOUT_MANIFEST.json').read_bytes())
    check(h['development']==DIGEST and sha(SEALED/'test.jsonl')==h['index'],'sealed index')
    for name,value in m['files'].items():check(sha(DEV/name)==value,'source file')
    lock=json.loads((AUD/'source_lock.json').read_bytes())
    check(sha(AUD/'source_normalized.jsonl')==lock['normalized'],'source lock')
    total=Counter()
    selected={}
    with (audit/'all_views.jsonl').open('w',encoding='utf8') as f:
        for r in lines(AUD/'source_normalized.jsonl'):
            ts=r['tokens']
            total[r['view']]+=1
            total['no_target']+=int(ts is None)
            target=transform(r['raw']) if ts else None
            if ts:
                check(len(ts)==len(target) and transform('|'.join(target))==target,'boundary count or stability')
                if r['view']=='front':
                    check(r['key'] not in selected,'duplicate source')
                    selected[r['key']]=target
            write_line(f,dict(src=r['src'],line=r['line'],view=r['view'],src_hash=r['src_hash'],
                              tokens=target))
    check(sum(total[v] for v in lock['views'])==84453,'original scope')
    old=Counter()
    freq=Counter()
    triples=Counter()
    equivalents=defaultdict(set)
    mappings=Counter()
    for r in source_rows('train'):
        ts=r['tokens']
        new=selected[r['key']]
        old.update(ts)
        mappings.update(zip(ts,new,strict=True))
        freq.update(new)
        triples.update(contexts(new))
        for a,b in zip(ts,new,strict=True):equivalents[b].add(a)
    ids={w:i for i,w in enumerate(sorted(freq),1)}
    overlaps={}
    stats={}
    covered=Counter()
    lost=Counter()
    collision_rows=[]
    for s in ROLES:
        path=(seal if s=='test' else dev)/(s+'.jsonl')
        c=Counter()
        with path.open('w',encoding='utf8') as f, (audit/(s+'_trace.jsonl')).open('w',encoding='utf8') as trace:
            for r in source_rows(s):
                ts=r['tokens']
                new=selected[r['key']]
                check(r['split']==s and transform('|'.join(new))==new and len(ts)==len(new),'boundaries')
                check(required(new)<=r['frames'],'CTC length')
                check(overlaps.setdefault(new,s)==s,'cross-split collision')
                c.update(clips=1,tokens=len(ts),changed_clips=int(list(new)!=ts),changed_tokens=sum(x!=y for x,y in zip(ts,new)),
                         added_repeat=required(new)-required(ts))
                if s=='train':
                    r['target_ids']=[ids[t] for t in new]
                    r['weight']=sum(round(1e9*triples[t]**-.5) for t in contexts(new))/(1e9*len(new))
                else:
                    check('target_ids' not in r and 'weight' not in r,'reference only')
                if s=='validation':
                    c.update(old_oov=sum(t not in old for t in ts),new_oov=sum(t not in ids for t in new),
                             old_oov_clips=int(any(t not in old for t in ts)),new_oov_clips=int(any(t not in ids for t in new)))
                    for a,b in zip(ts,new):
                        if a not in old and b in ids:covered[a,b]+=1
                        if a in old and b not in ids:lost[a,b]+=1
                write_line(trace,dict(key=r['key'],old=ts,new=new))
                r['tokens']=new
                write_line(f,r)
        check(c['clips']==ready['totals'][s]['clips'] and c['tokens']==ready['totals'][s]['tokens'],'totals')
        stats[s]=c
    for w,v in sorted(equivalents.items()):
        if len(v)>1:collision_rows.append([w,' | '.join(sorted(v)),freq[w],ids[w]])
    write_csv(audit/'train_collisions.csv',['Nhãn mới','Các nhãn ban đầu','Số lượt train','ID mới'],collision_rows)
    write_csv(audit/'train_map.csv',['Nhãn cũ','Nhãn mới','ID mới','Lượt train'],((g,w,ids[w],n) for (g,w),n in sorted(mappings.items())))
    write_csv(audit/'additional_coverage.csv',['Validation cũ','Mã mới','Dạng gặp trong train','Lượt'],
              ((a,b,' | '.join(sorted(equivalents[b])),n) for (a,b),n in covered.most_common()))
    write_csv(audit/'new_oov.csv',['Validation cũ','Dạng không có trong train','Lượt'],((*k,n) for k,n in lost.most_common()))
    write_csv(audit/'train_vocabulary.csv',['ID','Gloss','Lượt train'],((i,g,freq[g]) for g,i in ids.items()))
    check(stats['validation']['old_oov']+sum(lost.values())-sum(covered.values())==stats['validation']['new_oov'],'accounting')
    dump(dev/'units.json',dict(blank_id=0,gloss_to_id=ids,train_sha256=sha(dev/'train.jsonl')))
    m.update(name=version,parent_digest=DIGEST,classes=len(ids)+1,files={f:sha(dev/f) for f in m['files']})
    dump(dev/'DIRECT_MANIFEST.json',m)
    dg=sha(dev/'DIRECT_MANIFEST.json')
    h.update(name=version,development=dg,index=sha(seal/'test.jsonl'))
    dump(seal/'HOLDOUT_MANIFEST.json',h)
    for s in ROLES:
        target=(seal if s=='test' else dev)/(s+'.jsonl')
        for a,b in zip_longest(source_rows(s),lines(target)):
            check(a['key']==b['key'] and list(selected[a['key']])==b['tokens'],'verification failed')
            check(all(a[k]==b[k] for k in a if k not in ('weight','target_ids','tokens')),'metadata')
    tr,val,vocab,proof=loader(dev,dg,DEV/'shards',verify_shards=False)
    check(proof['oov']==stats['validation']['new_oov'] and len(vocab)==len(ids),'vocabulary')
    package=stage/archive_name
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
        for n in ('train.jsonl','validation.jsonl','units.json','DIRECT_MANIFEST.json'):z.write(dev/n,n)
    with zipfile.ZipFile(package) as z:check(z.testzip() is None and len(z.namelist())==4,'zip')
    result=dict(status='CHECKED_LABELS_ONLY',parent=DIGEST,compared_to=compared_to,name=version,source_rows=total,
                development=dg,holdout=sha(seal/'HOLDOUT_MANIFEST.json'),index_archive=sha(package),
                old_types=len(old),lost=sum(lost.values()),covered=sum(covered.values()),types=len(ids),classes=len(ids)+1,collisions=len(collision_rows),
                stats=stats,model_updates=0,evaluation_performed=False)
    dump(stage/'CHECKS.json',result)
    print(result)


if __name__=='__main__':
    guard()
    check(not DEST.exists(),'already exists')
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
        stage=Path(tmp)/'build'
        stage.mkdir()
        write_overlay(stage)
        stage.rename(DEST)
