"""High-recall pose envelope, ordered one-to-one full RAW137 matching, conflicts only."""
import csv
from scripts.m4v21_index import *
import scripts.m4v21_candidates as sc
sc.TOL=.020001
def lcs(mask):
    s=0
    for row in np.packbits(mask,axis=1,bitorder='little'):
        x=int.from_bytes(row.tobytes(),'little')|s
        s=x&~(x-((s<<1)|1))
    return s.bit_count()
def aligned(a,b):
    na,nb=len(a),len(b)
    need=(9*max(na,nb)+9)//10
    if min(na,nb)<need:return 0,0
    if na==nb and np.array_equal(a,b):return na,na
    x,y=anchors(a)[:,:14],anchors(b)[:,:14]
    # At least need monotone pairs implies at most n-need skipped frames in each clip.
    d=np.arange(na)[:,None]-np.arange(nb)[None,:]
    mat=(d<=na-need)&(d>=need-nb)
    for k in (10,11,12,13,0,1,2,3,4,5,6,7,8,9):
        mat&=np.abs(x[:,None,k]-y[None,:,k])<=.020
    rough=lcs(mat)
    if rough<need:return rough,0
    i,j=np.where(mat)
    for start in range(0,len(i),512):
        u=i[start:start+512];v=j[start:start+512]
        p=a[u];q=b[v]
        pv=p[:,:,3]>0;qv=q[:,:,3]>0
        valid=pv&qv
        ok=(valid.sum(1)>=.90*(pv|qv).sum(1)) & (valid[:,42:49].sum(1)>=5)
        ok&=(pv[:,[0,21]]==qv[:,[0,21]]).all(1)
        sq=(p[:,:,:3].astype('d')-q[:,:,:3])**2
        xy=(sq[:,:,0]+sq[:,:,1])*valid
        ok&=(xy.sum(1)<=.007**2*valid.sum(1))
        ok&=((sq[:,:,2]*valid).sum(1)<=.03**2*valid.sum(1))
        for sl in (slice(0,21),slice(21,42),slice(42,55)):
            ok&=xy[:,sl].sum(1)<=.010**2*valid[:,sl].sum(1)
        mat[u,v]=ok
    return rough,lcs(mat)
def tests():
    rng=np.random.default_rng(21)
    a=rng.random((100,137,4),dtype=np.float32);a[:,:,3]=1.
    b=a[5:].copy()
    b[:,:,:3]+=.0001
    for cand,match in [(a,100),(b,95),(a[:90],90),(a[:89],0),(a[::-1],0)]:
        bb=np.array([bounds(a),bounds(cand)])
        if match:assert len(list(sc.shortlist(bb[:,:,:,:14],np.array([100,len(cand)]))))==1
        assert aligned(a,cand)[1]==match
    b=a.copy();b[:,:42,0]+=.04
    assert aligned(a,b)[1]==0
    # Compare bitset LCS with reference DP.
    for n in (6,12,21):
        m=rng.random((n,n+1))<.3
        t=np.zeros((n+1,n+2),int)
        for i,j in np.ndindex(m.shape):t[i+1,j+1]=max(t[i,j]+int(m[i,j]),t[i,j+1],t[i+1,j])
        assert lcs(m)==t[-1,-1]
    print('controls PASS')
def scan():
    tests()
    v=json.loads((WORK/'verified.json').read_bytes())
    check(v['metadata']==sha(WORK/'meta.jsonl') and v['bounds']==sha(WORK/'bounds.npy'),'index hash')
    meta=list(rows(WORK/'meta.jsonl'))
    b=np.load(WORK/'bounds.npy',mmap_mode='r')
    n=np.array([r[4] for r in meta])
    pairs=list(sc.shortlist(b[:,:,:,:14],n))
    del b
    print('pose candidates',len(pairs),flush=True)
    ids={k for ij in pairs for k in ij}
    # Disk-backed compact cache for shortlisted clips only.
    tmp=WORK/'shortlist'
    tmp.mkdir(exist_ok=True)
    with zipfile.ZipFile(TEST) as z:
        last=None
        for k in sorted(ids):
            r=meta[k]
            if (tmp/f'{k}.npy').exists() and hashlib.sha256(np.load(tmp/f'{k}.npy',allow_pickle=False)).hexdigest()==r[5]:continue
            if last!=r[2]:
                a=None
                wait_mem(550)
                a=read_array(r[2],z);last=r[2]
            np.save(tmp/f'{k}.npy',points(a,r),allow_pickle=False)
        a=None
    conflicts=[]
    metrics=Counter(total_pairs=len(meta)*(len(meta)-1)//2,pose_candidates=len(pairs))
    with (WORK/'pair_details.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['key_a','key_b','frames_a','frames_b','pose_lcs','full_lcs_if_pose_pass','same_gloss','same_sha','conflict'])
        for i,j in pairs:
            wait_mem()
            x,y=[np.load(tmp/f'{k}.npy',allow_pickle=False) for k in (i,j)]
            a,c=meta[i],meta[j]
            rough,count=aligned(x,y)
            length=max(len(x),len(y))
            equal=a[6]==c[6]
            hit=count*10>=9*length
            metrics.update(pose_pass=int(rough*10>=9*length),full_pass=int(hit),same_label_pass=int(hit and equal))
            if hit and not equal:
                conflicts.append(dict(a=a[0],b=c[0],frames=count,coverage=count/length,same_sha=a[5]==c[5]))
            w.writerow([a[0],c[0],len(x),len(y),rough,count,equal,a[5]==c[5],hit and not equal])
    seen=defaultdict(list)
    for r in meta:seen[r[5]].append(r)
    for rs in seen.values():
        if len({tuple(r[6]) for r in rs})>1:
            assert all(any(r[0] in [p['a'],p['b']] for p in conflicts) for r in rs)
    metrics['conflicting_pairs']=len(conflicts)
    proof=dict(metrics=metrics,conflicts=conflicts,source=v,script=sha(Path(__file__)))
    dump(WORK/'hits.json',proof)
    print(proof)
if __name__=='__main__':scan()
