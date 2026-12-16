"""Read-only DirectGloss scoring. Test access requires separate, explicit opt-in."""
from collections import Counter, defaultdict
import json, time, re
from .data import np, sha, guard, check, identity, load_raw
from .selected import CHUNK, EPOCH, FILES, NAME, TRAIN, VALID

HOLD='2e3c990c6b232e9c5296233eabe680089435ba7b2a9b29caf77fcadb0ce1f68f'
PARENT='c4686e1dd3e7e1c325a212ccf38a2a978cff76fc4623d84c0e9c0c7eb6e2a262'
SPLIT='56a73c0678f47abc8a183ebd27c902e8f01127649219934bb1448f1e3fe042b8'
COUNT=2722

def check_lock(lock):
    check(sha(lock)==HOLD,'Expected CLEAN151 sealed manifest')
    m=json.loads(lock.read_bytes())
    check(m['development']==PARENT and m['split']==SPLIT and m['count']==COUNT and
          all(re.fullmatch(r'test_\d{4}\.npy',n) for n in m['shards']),'holdout identity')
    return {'test.jsonl':m['index'],**{'shards/'+k:v for k,v in m['shards'].items()}}

def signature(r):
    return [identity(r[k]) for k in ('key','sid','component','sha','tokens')]

def rows_for_final(root, excluded, *, authorized=False):
    check(authorized is True,'Test locked')
    files=check_lock(root/'HOLDOUT_MANIFEST.json')
    allowed_shards={k.split('/')[-1] for k in files if k.startswith('shards/')}
    for name,h in files.items():
        guard()
        p=root/name
        check(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve())
              and sha(p)==h,'Invalid test input')
    seen=set(); blobs=set(); rows=[]
    with (root/'test.jsonl').open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            check(r['split']=='test' and r['file'] in allowed_shards and r['fps']==30 and
                  r['frames']>0 and r['offset']>=0 and r['tokens'] and all(isinstance(w,str) and w for w in r['tokens']),'invalid row')
            check(r['key'] not in seen and r['sha'] not in blobs and
                  all(v not in bad for v,bad in zip(signature(r),excluded,strict=True)),'overlap or duplicate')
            seen.add(r['key']);blobs.add(r['sha']);rows.append(r)
    check(len(rows)==COUNT,'test count')
    return rows

def edits(ref,hyp):
    prev=[(j,0,0,j) for j in range(len(hyp)+1)]
    for i,x in enumerate(ref,1):
        row=[(i,0,i,0)]
        for j,y in enumerate(hyp,1):
            a,b,c=prev[j-1],prev[j],row[-1]
            row.append(a if x==y else min((a[0]+1,a[1]+1,a[2],a[3]),(b[0]+1,b[1],b[2]+1,b[3]),(c[0]+1,c[1],c[2],c[3]+1)))
        prev=row
    return prev[-1]

def add(groups,ref,hyp,vocab):
    e,s,d,i=edits(ref,hyp)
    oov=sum(g not in vocab for g in ref)
    for k in ('all','oov' if oov else 'in_vocab','len1_3' if len(ref)<=3 else 'len4_6' if len(ref)<=6 else 'len7_plus'):
        groups[k].update(dict(clips=1,N=len(ref),errors=e,S=s,D=d,I=i,empty=int(not hyp),
                              correct=int(not e),predicted=len(hyp),oov_tokens=oov))
    return e,s,d,i

def metrics(groups):
    return {k:dict(c,wer=c['errors']/c['N'],exact=c['correct']/c['clips'],
                   deletion_rate=c['D']/c['N'],length_ratio=c['predicted']/c['N']) for k,c in groups.items()}

def infer(net,vocab,x):
    from .model import Stream
    from .selected import decode
    guard()
    check(x.ndim==3 and x.shape[1:]==(137,4) and len(x)>0 and np.isfinite(x).all(),'invalid keypoints')
    stream=Stream(net,CHUNK)
    finish=elapsed=0.;first=None
    for j in range(0,len(x),CHUNK):
        end=min(j+CHUNK,len(x))
        t=time.perf_counter()
        new=stream.push(x[j:end],final=end==len(x))
        dt=time.perf_counter()-t
        elapsed+=dt
        finish=max(finish,end/30)+dt
        if new and first is None:first=finish
    return decode(stream.tokens,vocab),elapsed,first,finish-len(x)/30

def smoke(net,vocab,folder):
    refs=json.loads((folder/'probe.json').read_bytes())
    check(len(refs)==12,'probe count')
    for i,r in enumerate(refs):
        x=load_raw(r,folder)
        hyp,*_=infer(net,vocab,x)
        check(hyp==r['expected'],f'Validation prediction mismatch {i}')
    print('VALIDATION_REPLAY_PASS 12/12 • saved E22 predictions, not accuracy')
    return FILES['model.pt']

def evaluate(net,vocab,folder,output,*,authorized=False,passed=None,excluded=None):
    check(authorized is True and passed==FILES['model.pt'],'Test locked or validation incomplete')
    check(excluded is not None and len(excluded)==5 and all(excluded),'Missing development exclusion list')
    rows=rows_for_final(folder,excluded,authorized=True)
    output.mkdir(exist_ok=False,parents=True)
    times=[];tails=[];frames=0;duration=0.;groups=defaultdict(Counter);known=set(vocab)
    with (output/'predictions.jsonl').open('x',encoding='utf8') as f:
        for i,r in enumerate(rows,1):
            guard()
            x=load_raw(r,folder/'shards')
            hyp,sec,first,tail=infer(net,vocab,x)
            ref=r['tokens']
            e,s,d,ins=add(groups,ref,hyp,known)
            if first is not None:times.append(first)
            frames+=len(x);duration+=sec;tails.append(tail*1000)
            print(json.dumps(dict(key=r['key'],ref=ref,hyp=hyp,errors=e,S=s,D=d,I=ins,first_s=first,end_ms=tail*1000),
                             ensure_ascii=False),file=f)
            if i%250==0:print('EVAL',i,'/',COUNT,flush=True)
    check(groups['all']['clips']==COUNT,'incomplete run')
    report=dict(model=NAME,epoch=EPOCH,weights=FILES['model.pt'],manifest=HOLD,split='test',test_used=True,
                optimizer_updates=0,chunk=CHUNK,fps=30,decoder='CTC greedy direct gloss',precision='FP32',
                stream=metrics(groups),seconds=duration,frames=frames,rtf=duration/(frames/30),
                first_s_p50_p95=np.percentile(times,[50,95]).tolist() if times else None,
                end_ms_p50_p95=np.percentile(tails,[50,95]).tolist(),device=str(net.omega.device),
                predictions_sha256=sha(output/'predictions.jsonl'))
    (output/'results.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report
