"""Build direct-gloss data from the two source annotation CSVs before assigning any split."""
import argparse
import gc
import hashlib
import io
import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from scripts.direct25_package import SOURCE_ROOT

from m4.data import REV, guard, check, sha, identity, dump, np, ram
from scripts.build_splits import FIELDS, DSU
from scripts.m4_v2_policy import base, sequence, flags, HARD, transcript_group
from scripts.gloss_direct_b import contexts, normalize, lines, write_line, write_csv, required
from src.data.csv_io import annotation_rows

OUT = (SOURCE_ROOT / 'DOANTN_GLOSS_80_10_10')
AUD = OUT/'audit_private'
DEV = OUT/'development'
SEALED = OUT/'sealed'
EVIDENCE = Path('.state/m4_v21_dedup')
ORIG_SHARDS = (SOURCE_ROOT / 'DOANTN_Storage/processed/shards')
ORIG_ZIP = (SOURCE_ROOT / 'DOANTN_FINAL_TEST_DATA.zip')
ROLES = ('train','validation','test')
SEED = 42
NAME = 'FRONT_DIRECT_GLOSS_B_801010_R1'


def evidence():
    p = EVIDENCE/'hits.json'
    check(sha(p)=='3f15399528ce4e8813afb4258d5956951a80b995f4813ca82d1eeb14f62b094d', 'conflict audit')
    proof = json.loads(p.read_bytes())
    check(sha(EVIDENCE/'meta.jsonl')==proof['source']['metadata'], 'feature index')
    return {pair[k] for pair in proof['conflicts'] for k in ('a','b')}


def csv_sources():
    m=json.loads(Path('data/raw/SOURCE_MANIFEST.json').read_bytes())
    check(m['revision']==REV,'raw revision')
    records={Path(a['path']).name:a['sha256'] for a in m['files']}
    paths=[Path(f'data/raw/labels/Dataset_full_{s}.csv') for s in ('lab','real')]
    for p in paths:
        check(sha(p)==records[p.name],'CSV digest')
    return paths


def lexical(raw):
    parts=[base(g) for g in raw.split('|')]
    if not all(parts):
        return None, ['missing_internal' if not any(parts) or not all(parts[1:-1]) else 'empty_edge']
    prev=sequence(parts)
    tags=flags(parts,prev)
    if not prev or any(not any(ch.isalnum() for ch in t) or set(t)&set('▁␠|\ufffd') for t in prev):
        return None, sorted(tags|{'invalid_text'})
    pairs=[normalize(g) for g in prev]
    check(all(g==v+mark and normalize(v)==(v,'') for g,(v,mark) in zip(prev,pairs)), 'reversibility')
    return dict(tokens=[a for a,b in pairs],punctuation=[b for a,b in pairs]), sorted(tags)


def normalize_all():
    """No split files, previous assignments, vocab or recognition outputs in this phase."""
    guard()
    check(sha('scripts/m4_v2_policy.py')=='a4cd90a87b94b6f4182ae8cae939a92d01d4dcb4b82275db121c9888a1a6aa9a','base policy')
    paths=csv_sources()
    views=Counter()
    missing=Counter()
    tmp=AUD/'source.part'
    with tmp.open('w',encoding='utf8') as f:
        for p in paths:
            for i,row in enumerate(annotation_rows(p,set(FIELDS)),2):
                if i%500==0:guard()
                view=base(row['view'])
                views[view]+=1
                result,tags=lexical(row['Sign_sentence'])
                if result is None:
                    missing[view]+=1
                write_line(f,dict(src=p.name,line=i,view=view,key='train/'+row['Sentence_video_path'],
                      sid=row['ID_sentence'],record=[base(row[k]) for k in ('scene','group','ID_video','video_belong_id')],
                      src_hash=identity([row[k] for k in FIELDS]),sentence=row['Sentence'],
                      transcript_group=transcript_group(row['Sentence']),raw=row['Sign_sentence'],
                      flags=tags,**(result or {'tokens':None,'punctuation':None})))
    check(views==dict(front=28151,left=28151,right=28151),'all views')
    full=AUD/'source_normalized.jsonl'
    tmp.replace(full)
    lock=dict(version=NAME,seed=SEED,ratio=[80,10,10],source_revision=REV,views=views,unusable=missing,
              inputs={p.name:sha(p) for p in paths},normalized=sha(full),
              policies={n:sha('scripts/'+n) for n in ('gloss_direct_b.py','m4_v2_policy.py','gloss_resplit.py')})
    dump(AUD/'source_lock.json',lock)
    print('SOURCE_FIRST',views,missing,flush=True)


def grouping_keys(r):
    keys=[('sid',r['sid']),('record',tuple(r['record'])),('sentence',tuple(r['tokens'])),('sha',r['sha'])]
    if r['transcript_group']:keys.append(('text',r['transcript_group']))
    return keys


def allocate(components):
    """Seeded bin packing by component size. No label frequencies or predictions used."""
    groups=sorted(components.items())
    random.Random(SEED).shuffle(groups)
    groups.sort(key=lambda g:-len(g[1]))
    n=sum(len(v) for _,v in groups)
    side=round(n/10)
    targets=(n-2*side,side,side)
    have=[0,0,0]
    result={}
    for tag,group in groups:
        free=[i for i in range(3) if targets[i]-have[i]>=len(group)]
        i=min(free or range(3),key=lambda i:(have[i]/targets[i],i))
        have[i]+=len(group)
        for k in group:
            check(k not in result,'duplicate key')
            result[k]=(ROLES[i],tag)
    check(max(abs(x-y) for x,y in zip(targets,have))<=3,'split tolerance')
    return result, targets


def assign():
    guard()
    full=AUD/'source_normalized.jsonl'
    lock=json.loads((AUD/'source_lock.json').read_bytes())
    check(sha(full)==lock['normalized'],'normalization must precede split')
    conflict=evidence()
    # Old roles are used for provenance only. No membership constraints inherited.
    cache={a[0]:a[1:] for a in lines(EVIDENCE/'meta.jsonl')}
    check(len(cache)==27982 and len(conflict)==2,'inventory')
    variants={}
    reasons=defaultdict(set)
    keys=[]
    dsu=DSU(len(cache))
    seen={}
    rejected=Counter()
    src=AUD/'front_joined.jsonl'
    with src.open('w',encoding='utf8') as out, (AUD/'rejected_source.jsonl').open('w',encoding='utf8') as reject:
        for r in lines(full):
            if r['view']!='front':continue
            k,sid=r['key'],r['sid']
            if k not in cache:
                check(not r['tokens'],'missing tensor for valid sentence')
                rejected.update(r['flags'])
                write_line(reject,r)
                continue
            old,f,start,n,h,previous,sid0=cache.pop(k)
            check(sid and sid0==sid and list(sequence(r['raw']))==previous,'source linkage')
            r.update(file=f,offset=start,frames=n,sha=h,old=old)
            tags=set(r['flags']) & HARD
            if tags:reasons[sid].update(tags)
            if variants.setdefault(sid,r['tokens'])!=r['tokens']:reasons[sid].add('inconsistent_id')
            if not r['tokens']:reasons[sid].add('invalid_text')
            elif required(r['tokens'])>n:reasons[sid].add('ctc_length')
            i=len(keys)
            keys.append(k)
            if r['tokens']:
                for sig in grouping_keys(r):
                    j=seen.setdefault(sig,i)
                    if i!=j:dsu.union(i,j)
            write_line(out,r)
    check(not cache and len(keys)==27982 and sum(rejected.values())==169,'source completeness')
    del cache,seen,variants
    gc.collect()
    guard()
    pool=defaultdict(list)
    quarantine=Counter()
    with (AUD/'quarantine.jsonl').open('w',encoding='utf8') as f:
        for i,r in enumerate(lines(src)):
            why=sorted(reasons.get(r['sid'],()))
            if r['key'] in conflict:why.append('conflicting_frames')
            if why:
                quarantine['conflict' if r['key'] in conflict else 'annotation']+=1
                write_line(f,dict(key=r['key'],sid=r['sid'],reason=why))
            else:pool[dsu.find(i)].append(r['key'])
    components={identity(sorted(g)):g for g in pool.values()}
    assignment,target=allocate(components)
    moves=Counter()
    counts=Counter()
    groups=Counter()
    path=AUD/'assigned.jsonl'
    with path.open('w',encoding='utf8') as f:
        for r in lines(src):
            if r['key'] not in assignment:continue
            s,tag=assignment[r['key']]
            r.update(split=s,component=tag)
            counts[s]+=1
            moves[r['old']+' -> '+s]+=1
            write_line(f,r)
    for g in pool.values():groups[assignment[g[0]][0]]+=1
    check(sum(counts.values())+sum(quarantine.values())+sum(rejected.values())==28151,'front reconciliation')
    check(quarantine['conflict']==2,'conflict handling')
    result=dict(counts=counts,targets=target,groups=groups,quarantine=quarantine,source_rejected=rejected,
                moves=moves,allocation=sha(path),source_lock=sha(AUD/'source_lock.json'))
    dump(AUD/'split_lock.json',result)
    print('SPLIT_LOCK',result,flush=True)


def plan():
    check(not OUT.exists(), 'existing release retained')
    check(shutil.disk_usage(OUT.parent).free>16*2**30,'free space')
    AUD.mkdir(parents=True)
    normalize_all()
    assign()

if __name__=='__main__':
    plan()
