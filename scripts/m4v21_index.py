"""Read verified train, validation, test and quarantined samples without altering any frozen files."""
import json,zipfile,io,hashlib,time,sys,os
from pathlib import Path
from scripts.direct25_package import SOURCE_ROOT
from collections import defaultdict, Counter
from m4.data import sha,check,guard,ram,identity,np,dump
from scripts.m4_v2_policy import sequence
BASE=Path('.state/m4_dataset_v2_20261213')
WORK=Path('.state/m4_v21_dedup')
SRC=(SOURCE_ROOT / 'DOANTN_Storage/processed/shards')
TEST=(SOURCE_ROOT / 'DOANTN_FINAL_TEST_DATA.zip')
PREV=(SOURCE_ROOT / 'DOANTN_M4V2_TEST_QC_PRIVATE/M4_V2_TEST_QC_PRIVATE.zip')
PREV_SHA='47d2b9bce032b787393d52056b5322c73cab1b693427f47f5ad44dd9064b7a04'
TEST_BIND='d7061c9834030b1026ed9eb6efe75a0bebb868208529bc40d85bd0840936b0b2'
def wait_mem(floor=512):
    for _ in range(120):
        if ram()>=floor:return
        time.sleep(2)
    guard(floor)
def rows(p):
    with p.open(encoding='utf8') as f:
        for line in f:yield json.loads(line)
def metadata():
    WORK.mkdir(exist_ok=True,parents=True)
    lock=json.loads((BASE/'FROZEN.json').read_bytes())['files']
    lookup={}
    for name in ('development/train.jsonl','development/validation.jsonl','audit/quarantine.jsonl','sealed/test.jsonl'):
        p=BASE/name
        check(sha(p)==lock[name.replace('/','\\')],'frozen labels')
        for r in rows(p):
            k=r['key']
            check(k not in lookup and list(sequence(r['raw_sign_sentence']))==r['tokens'],'source')
            lookup[k]=[r['split'],r.get('file'),r.get('offset'),r.get('frames'),r.get('sha'),r['tokens'],r['sid']]
    wait_mem()
    check(sha(PREV)==PREV_SHA,'prior holdout')
    with zipfile.ZipFile(PREV) as z:kept={json.loads(l)['key'] for l in z.open('test.jsonl')}
    with zipfile.ZipFile(TEST) as z:
        b=z.read('TEST_DATA_MANIFEST.json')
        check(hashlib.sha256(b).hexdigest()==TEST_BIND,'test source')
        for n,v in json.loads(b)['files'].items():
            if not n.endswith('.manifest.json'):continue
            b=z.read(n)
            check(hashlib.sha256(b).hexdigest()==v['sha256'],'shard metadata')
            m=json.loads(b)
            for s in m['samples']:
                k=s['key']
                a=lookup[k]
                check(a[0]=='test' and not a[1] and s['sentence_id']==a[6] and list(sequence(s['glosses']))==a[5],'test mapping')
                if k not in kept:a[0]='test_review'
                a[1:5]=[n.replace('.manifest.json','.npy'),s['frame_offset'],s['frames'],m['sample_sha256'][k]]
    check(len(lookup)==27982 and all(a[1] for a in lookup.values()),'population')
    p=WORK/'meta.jsonl'
    with p.with_suffix('.part').open('w',encoding='utf8') as f:
        for k,a in sorted(lookup.items(),key=lambda t:(t[1][1],t[1][2])):
            print(json.dumps([k,*a],ensure_ascii=False),file=f)
    p.with_suffix('.part').replace(p)
def read_array(name,z):
    if name.startswith('shards/'):
        return np.load(io.BytesIO(z.read(name)),allow_pickle=False)
    return np.load(SRC/name,mmap_mode='r',allow_pickle=False)
def points(a,r):
    k,part,filename,offset,n,digest,ts,sid=r
    x=a[offset:offset+n]
    check(x.shape==(n,137,4) and x.dtype==np.float32 and hashlib.sha256(x).hexdigest()==digest and np.isfinite(x).all(),'SHA or tensor '+k)
    return x
# Necessary projections for the frame predicate. Absent landmarks receive one sentinel.
JOINTS=[42,43,44,45,46,47,48,0,21,8,29,12,33]
def anchors(x):
    t=x[:,JOINTS]
    return np.where(t[:,:,3:4]>0,t[:,:,:2],-5.).reshape(len(t),-1)
def bounds(x):
    n=len(x)
    m=(9*n+9)//10
    rank=np.array([0,1,2,3,4,5,6,7,8,9,10])*(m-1)//10
    s=np.sort(anchors(x),axis=0)
    return np.stack([s[rank],s[rank+n-m]])
def prepare():
    metadata()
    import gc
    gc.collect()
    meta=list(rows(WORK/'meta.jsonl'))
    groups=defaultdict(list)
    for i,r in enumerate(meta):groups[r[2]].append(i)
    folder=WORK/'bounds'
    folder.mkdir(exist_ok=True)
    print('source',Counter(r[1] for r in meta),flush=True)
    with zipfile.ZipFile(TEST) as z:
        for j,(name,inds) in enumerate(groups.items()):
            dest=folder/(identity([sha(Path(__file__)),name,[(i,meta[i][5]) for i in inds]])+'.npz')
            if dest.exists():continue
            wait_mem(560)
            a=read_array(name,z)
            results=[]
            for i in inds:
                if i%64==0:wait_mem()
                x=points(a,meta[i])
                results.append(bounds(x))
                del x
            del a
            with dest.with_suffix('.part').open('wb') as f:np.savez(f,inds=inds,data=results)
            dest.with_suffix('.part').replace(dest)
            if j%20==0:print(j+1,len(groups),flush=True)
    y=np.lib.format.open_memmap(WORK/'bounds.npy',mode='w+',dtype='f',shape=(len(meta),2,11,len(JOINTS)*2))
    for name,inds in groups.items():
        dest=folder/(identity([sha(Path(__file__)),name,[(i,meta[i][5]) for i in inds]])+'.npz')
        with np.load(dest,allow_pickle=False) as z:
            check(np.array_equal(z['inds'],inds),'indices')
            y[inds]=z['data']
    y.flush()
    dump(WORK/'verified.json',dict(samples=len(meta),frames=sum(r[4] for r in meta),metadata=sha(WORK/'meta.jsonl'),bounds=sha(WORK/'bounds.npy')))
    print('indexed',len(meta),flush=True)
if __name__=='__main__':prepare()
