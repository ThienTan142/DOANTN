"""Provably necessary order-statistic interval filters for >=90% ordered matches."""
from scripts.m4v21_index import *
TOL=.012
def shortlist(b,n):
    order=np.argsort(n,kind='stable')
    lengths=n[order]
    right=np.searchsorted(lengths,10*lengths//9,side='right')
    lo,hi=b[:,0],b[:,1]
    dims=[(5,0),(5,1),(5,10),(5,11),(5,12),(5,13),(3,2),(7,5),(2,10),(8,12)]
    u=np.array([lo[order,k,d] for k,d in dims])
    v=np.array([hi[order,k,d] for k,d in dims])
    for i,ii in enumerate(order):
        if i%1500==0:wait_mem()
        xs=slice(i+1,right[i])
        mask=(u[0,xs]<=v[0,i]+TOL)&(v[0,xs]>=u[0,i]-TOL)
        for d in range(1,4):
            mask&=(u[d,xs]<=v[d,i]+TOL)&(v[d,xs]>=u[d,i]-TOL)
        j=mask.nonzero()[0]+i+1
        if not j.size:continue
        ok=((u[4:,j]<=v[4:,i,None]+TOL)&(v[4:,j]>=u[4:,i,None]-TOL)).all(0)
        ids=order[j[ok]]
        if not ids.size:continue
        ok=((lo[ids]<=hi[ii]+TOL)&(hi[ids]>=lo[ii]-TOL)).all((1,2))
        for jj in ids[ok]:yield int(ii),int(jj)
def main():
    proof=json.loads((WORK/'verified.json').read_bytes())
    check(proof['metadata']==sha(WORK/'meta.jsonl') and proof['bounds']==sha(WORK/'bounds.npy'),'index')
    meta=list(rows(WORK/'meta.jsonl'))
    b=np.load(WORK/'bounds.npy',mmap_mode='r')
    lengths=np.array([r[4] for r in meta])
    counts=Counter()
    with (WORK/'candidates.csv').open('w') as f:
        for i,j in shortlist(b,lengths):
            counts['candidate_pairs']+=1
            if meta[i][6]==meta[j][6]:
                counts['same_label']+=1
                continue
            print(i,j,sep=',',file=f)
            counts['to_check']+=1
    counts['total_pairs']=len(meta)*(len(meta)-1)//2
    print(counts)
    dump(WORK/'candidate_counts.json',dict(counts))
if __name__=='__main__':main()
