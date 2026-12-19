"""Diagnostic only. Contrast RAW137 windows without training or using the held-out split."""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import product,combinations
import csv,hashlib,json,re,tempfile
import numpy as np
from m4.data import load_raw,guard,check,sha,dump
from scripts.gloss_clean151_oov_audit import ROOT,DEV,PIN,OUT,inputs,number_form
from scripts.gloss_resplit import lines,write_csv
from scripts.gloss_numbers_audit import expand

DEST=ROOT/'06_motion_review'
SHARDS=ROOT/'03_arrays'/'development'/'shards'
N=24


def samples(rows):
    with (OUT/'boundaries.csv').open(encoding='utf-8-sig') as f:
        targets=[(g,tuple(t.split(' | ')),int(n),int(m)) for g,n,t,m,*_ in list(csv.reader(f))[1:]]
    check(len(targets)==62 and len({g for g,*_ in targets})==60,'boundary inventory')
    singles=defaultdict(list)
    seqs=defaultdict(list)
    need={t for _,t,*_ in targets}
    for k,r in enumerate(rows):
        seq=tuple(r['tokens'])
        for i,g in enumerate(seq):
            singles[g].append((k,i,i+1))
            if r['split']=='train':
                for m in (2,3,4,5):
                    if i+m<=len(seq) and seq[i:i+m] in need:
                        seqs[seq[i:i+m]].append((k,i,i+m))
    for g,t,n,m in targets:
        a,b=singles[g],seqs[t]
        check((len(a),len(b))==(n,m) and all(rows[k]['split']=='validation' for k,_,_ in a),'boundary population')
        yield 'boundary',g,' | '.join(t),a,b
    for g in sorted(singles):
        if g.isdigit() or not re.search('[0-9]',g):continue
        h=expand(g)
        if g==h or h not in singles:continue
        a,b=singles[g],singles[h]
        role=lambda group:{rows[k]['split'] for k,_,_ in group}
        tag='number_other'
        if number_form(g)==number_form(h) and ('train' not in role(a) or 'train' not in role(b)):
            tag='number_oov'
        yield tag,g,h,a,b


def span(seq,i,j,mode,n):
    # Two proxy duration models. Neither locates actual gloss boundaries.
    weights=[1 if mode==0 else len(g.split()) for g in seq]
    start=sum(weights[:i])/sum(weights)
    end=sum(weights[:j])/sum(weights)
    return round(start*n),round(end*n)


def descriptors(x):
    # per-frame shoulder origin, stable clip width. Separate two hand masks.
    xy=x[:,:,:2]
    sh=xy[:,43:45]
    width=np.linalg.norm(sh[:,0]-sh[:,1],axis=-1)
    ok=(x[:,43:45,3].min(axis=1)>0)&(width>1e-4)
    check(ok.any(),'no shoulders')
    scale=np.median(width[ok])
    rel=(xy-sh.mean(1)[:,None,:])/scale
    hands=[]
    for lo in [0,21]:
        u=rel[:,lo:lo+21]
        valid=(x[:,lo:lo+21,3].min(1)>0)&ok
        palm=np.linalg.norm(u[:,9]-u[:,0],axis=1)
        valid &= palm>.01
        size=np.median(palm[valid]) if valid.any() else 1.
        # Wrist XY and all 20 hand offsets. Mean squared finger error with 0.25 weight.
        z=np.concatenate([u[:,0],((u[:,1:]-u[:,:1])/size).reshape(len(x),-1)*(.25/20)**.5],axis=1)
        z[~valid]=0
        hands.append(np.column_stack((valid,z)))
    return np.stack(hands,1).astype(np.float32)


def sample_windows(rows,needed):
    data={}
    requested=defaultdict(list)
    for item in needed:requested[item[0]].append(item)
    coverage=[]
    for num,k in enumerate(sorted(requested,key=lambda k:(rows[k]['file'],rows[k]['offset']))):
        if num%100==0:guard()
        row=rows[k]
        check(row['split'] in ('train','validation') and row['file'].startswith(row['split']+'_'),'development')
        raw=load_raw(row,SHARDS)
        check(np.isfinite(raw).all(),'invalid array')
        points=descriptors(raw)
        for occ in requested[k]:
            windows=[]
            for m in range(2):
                start,stop=span(row['tokens'],*occ[1:],m,len(points))
                check(0<=start<stop<=len(points),'window')
                arr=points[start:stop]
                ratio=arr[:,:,0].any(axis=1).mean()
                windows.append(arr[np.linspace(0,len(arr)-1,N).round().astype(int)])
                coverage.append([row['key'],row['sid'],row['split'],occ[1],occ[2],m,start,stop,round(ratio,4)])
            data[occ]=np.stack(windows)
    return data,coverage,len(requested)


def distances(a,b):
    # Batched DTW with a 5-bin band. A missing position is never compared to a zero coordinate.
    x=a[:,:,:,1:].transpose(0,2,1,3)
    y=b[:,:,:,1:].transpose(0,2,1,3)
    sq=np.maximum((x*x).sum(-1)[:,:,:,None]+(y*y).sum(-1)[:,:,None,:]-2*(x@y.transpose(0,1,3,2)),0)
    va=a[:,:,:,0].transpose(0,2,1)[:,:,:,None]>0
    vb=b[:,:,:,0].transpose(0,2,1)[:,:,None,:]>0
    same=va&vb
    mismatch=(va^vb).sum(1)
    c=np.sqrt((sq*same).sum(1)/np.maximum(same.sum(1),1))
    c=np.where(same.any(1),c+.25*mismatch,1.)
    dp=np.full((len(x),N+1,N+1),np.inf)
    dp[:,0,0]=0
    for i in range(1,N+1):
        for j in range(max(1,i-5),min(i+5,N)+1):
            d=c[:,i-1,j-1]
            dp[:,i,j]=np.minimum(dp[:,i-1,j-1]+2*d,np.minimum(dp[:,i,j-1],dp[:,i-1,j])+d)
    result=dp[:,N,N]/(2*N)
    ok=(va.any(1).mean((1,2))>=.5)&(vb.any(1).mean((1,2))>=.5)
    return np.where(ok,result,np.nan)


def controls(rows,cases):
    # Pair B with a control of the same number of glosses, span position and recording group.
    # Prefer controls with similar duration. Require a different SID and non-overlapping target words.
    pool=defaultdict(list)
    for k,r in enumerate(rows):
        if r['split']=='train':pool[len(r['tokens']),r['key'].split('/')[1]].append(k)
    out={}
    for tag,g,h,a,b in cases:
        avoid={rows[o[0]]['sid'] for o in a+b}
        words=set((g+' '+h).split())
        for p in b:
            k,i,j=p
            row=rows[k]
            n=len(row['tokens'])
            candidates=pool[n,row['key'].split('/')[1]]
            def eligible(v):
                return rows[v]['sid'] not in avoid and not words.intersection(' '.join(rows[v]['tokens'][i:j]).split())
            other=min((v for v in candidates if eligible(v)),key=lambda v:abs(rows[v]['frames']-row['frames']),default=None)
            if other is not None:out[g,h,p]=(other,i,j)
    return out


def evaluate(dest):
    inputs()
    rows=[r for part in ('train','validation') for r in lines(DEV/(part+'.jsonl'))]
    cases=list(samples(rows))
    check(sum(c[0]=='number_oov' for c in cases)==5,'numeric target set')
    ctrl=controls(rows,cases)
    pairs=set()
    for tag,g,h,a,b in cases:
        for x,y in product(a,b):
            pairs.add((x,y))
            if (g,h,y) in ctrl:pairs.add((x,ctrl[g,h,y]))
        for l in (a,b):
            for u,v in combinations(l,2):
                if u[0]!=v[0] and rows[u[0]]['sid']==rows[v[0]]['sid']:pairs.add((u,v))
    data,coverage,nclips=sample_windows(rows,{w for p in pairs for w in p})
    write_csv(dest/'windows.csv',['clip','sid','split','gloss_start','gloss_stop','mode','start_frame','stop_frame','hand_ratio'],coverage)
    print('READ',nclips,len(pairs),Counter(c[0] for c in cases),flush=True)
    costs={}
    todo=sorted(pairs)
    for i in range(0,len(todo),96):
        if i%960==0:guard()
        batch=todo[i:i+96]
        a,b=[np.concatenate([data[p[j]] for p in batch]) for j in range(2)]
        for key,values in zip(batch,distances(a,b).reshape(-1,2)):
            costs[key]=values
    def values(group):
        if not group:return ['','']
        return [round(float(np.median(v)),5) if len(v) else '' for v in (z[np.isfinite(z)] for z in np.array(group).T)]
    results=[]
    details=[]
    for tag,g,h,a,b in cases:
        sid=lambda p:rows[p[0]]['sid']
        key=lambda p:rows[p[0]]['key']
        context=lambda p:(rows[p[0]]['tokens'][:p[1]],rows[p[0]]['tokens'][p[2]:])
        across=defaultdict(list)
        controls_by_pair=defaultdict(list)
        both=defaultdict(list)
        repeat=defaultdict(list)
        exact=usable=0
        for x,y in product(a,b):
            v=costs[x,y]
            u=ctrl.get((g,h,y))
            control=costs[x,u] if u else np.array([np.nan,np.nan])
            same=context(x)==context(y)
            exact+=same
            usable+=int(np.isfinite(v).all())
            sk=sid(x),sid(y)
            across[sk].append(v)
            if np.isfinite(v).all() and np.isfinite(control).all():
                both[sk].append(v)
                controls_by_pair[sk].append(control)
            details.append([tag,g,h,sid(x),sid(y),key(x),key(y),*values([v]),int(same),key(u) if u else '',*values([control])])
        for l in (a,b):
            for u,v in combinations(l,2):
                if u[0]!=v[0] and sid(u)==sid(v):repeat[sid(u)].append(costs[u,v])
        def aggregate(d):
            items=[values(z) for z in d.values()]
            return values([x for x in items if '' not in x])
        metrics=aggregate(across)
        positive=aggregate(repeat)
        paired=aggregate(both)
        baseline=aggregate(controls_by_pair)
        flag='không đủ dữ liệu'
        if '' not in paired+baseline:
            flag=['xa hơn cả hai','không ổn định','gần hơn cả hai'][sum(x<y for x,y in zip(paired,baseline))]
        results.append([tag,g,h,len(a),len(b),len(set(map(sid,a))),len(set(map(sid,b))),len(a)*len(b),
            usable,exact,*metrics,*positive,*paired,*baseline,flag])
    write_csv(dest/'pairs.csv',['group','A','B','sid_A','sid_B','clip_A','clip_B','dtw_gloss','dtw_words','equal_context','control_clip','control_gloss','control_words'],details)
    write_csv(dest/'review.csv',['group','A','B','occ_A','occ_B','sid_A','sid_B','pairs','usable','equal_context',
        'dtw_gloss','dtw_words','repeat_gloss','repeat_words','paired_gloss','paired_words','control_gloss','control_words','vs_control'],results)
    stats=dict(source=PIN,code=sha(__file__),clips=nclips,window_count=len(coverage),rows=len(results),pairs=len(details),
               model_loaded=False,training=False,test_used=False)
    for tag in ('boundary','number_oov','number_other'):
        subset=[r for r in results if r[0]==tag]
        stats[tag]=dict(unique=len(set(r[1] for r in subset)),options=len(subset),pairs=sum(r[7] for r in subset),
                       usable=sum(r[8] for r in subset),same_context=sum(r[9] for r in subset),control=Counter(r[-1] for r in subset))
    dump(dest/'stats.json',stats)
    print(stats)


if __name__=='__main__':
    check(not DEST.exists(),'review already present')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest=Path(tmp)/'motion'
        dest.mkdir()
        evaluate(dest)
        dest.rename(DEST)
