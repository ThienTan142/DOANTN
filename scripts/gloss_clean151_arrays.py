"""Repack RAW137 by new roles, streaming only the slices specified by the locked split."""
import hashlib,json
from collections import defaultdict,Counter
import numpy as np
from scripts.gloss_clean151 import ROOT,PART,verify
from scripts.gloss_resplit import AUD,DEV,SEALED,ROLES,lines,sha,check,guard,dump,write_line
from scripts.gloss_repack import check_shard

DATA=ROOT/'03_arrays'


def blocks(lock):
    check(sha(AUD/'arrays.json')=='d14fe4e1d762dc51b2160687b1b9d43a8005ba75ac0cdd76efa7576886b771d3','array catalog')
    catalog=json.loads((AUD/'arrays.json').read_bytes())
    check(sha(AUD/'positions.jsonl')==catalog['positions'],'layout')
    roles={r['key']:(r['split'],r['sha'],r['frames']) for r in lines(PART/'assigned.jsonl')}
    parts=defaultdict(list)
    for k,s,f,o,n,h in lines(AUD/'positions.jsonl'):
        if k not in roles:continue
        target,expected,count=roles.pop(k)
        check((h,n)==(expected,count) and f in catalog['shards'][s],'binding')
        path=(SEALED if s=='test' else DEV)/'shards'/f
        parts[target].append((str(path),o,n,h,k))
    check(not roles and {s:len(v) for s,v in parts.items()}==lock['counts'],'coverage')
    for s in ROLES:
        batch=[]
        size=0
        for x in sorted(parts[s]):
            if size+x[2]>44000:
                yield s,batch
                batch=[]
                size=0
            batch.append(x)
            size+=x[2]
        if batch:yield s,batch


def run():
    guard()
    lock=verify()
    DATA.mkdir(exist_ok=True)
    counter,frame_counts=Counter(),Counter()
    hashes=defaultdict(dict)
    tmp=DATA/'positions.part'
    with tmp.open('w',encoding='utf8') as index:
        for role,batch in blocks(lock):
            guard()
            folder=DATA/('sealed' if role=='test' else 'development')/'shards'
            folder.mkdir(parents=True,exist_ok=True)
            dest=folder/f'{role}_{counter[role]:04}.npy'
            temp=dest.with_suffix('.part')
            n=sum(x[2] for x in batch)
            if not dest.exists():
                with temp.open('wb') as f:
                    np.lib.format.write_array_header_1_0(f,dict(descr='<f4',fortran_order=False,shape=(n,137,4)))
                    last=None
                    for src,o,size,h,k in batch:
                        if src!=last:
                            arr=np.load(src,mmap_mode='r',allow_pickle=False)
                            last=src
                        view=arr[o:o+size]
                        check(view.shape==(size,137,4) and view.dtype==np.float32 and
                              hashlib.sha256(view).hexdigest()==h,'source digest')
                        f.write(memoryview(view).cast('B'))
                        del view
                    del arr
                check_shard(temp,batch)
                temp.rename(dest)
            else:check_shard(dest,batch)
            hashes[role][dest.name]=sha(dest)
            o=0
            for _,_,size,h,k in batch:
                write_line(index,[k,role,dest.name,o,size,h])
                o+=size
            check(o==n,'offset')
            frame_counts[role]+=n
            counter[role]+=1
            if counter.total()%20==0:print(dict(counter),flush=True)
    tmp.replace(DATA/'positions.jsonl')
    dump(DATA/'arrays.json',dict(split=lock['assigned'],positions=sha(DATA/'positions.jsonl'),
                                   frames=frame_counts,shards=hashes,code=sha(__file__)))
    print('ARRAYS PASS',counter,frame_counts)


if __name__=='__main__':
    run()
