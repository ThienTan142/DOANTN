"""Repack each split as separate RAW137 arrays. Restart verifies completed shards."""
from scripts.gloss_resplit import (AUD, DEV, SEALED, ROLES, ORIG_ZIP, ORIG_SHARDS, lines, guard, check,
                                  json, sha, identity, dump, hashlib, io, np, zipfile, write_line)
from collections import defaultdict, Counter
from pathlib import Path
import re

ALLOC='b889687abd22bf17b4a0fe092d6c61ed26ebfec17da49be6ba0e7e3f533b3e40'


def allocation():
    split=json.loads((AUD/'split_lock.json').read_bytes())
    check(sha(AUD/'assigned.jsonl')==split['allocation']==ALLOC,'wrong split')
    check(sha(AUD/'source_lock.json')==split['source_lock'],'source lock')
    return split


def groups():
    allocation()
    bins={s:[] for s in ROLES}
    for r in lines(AUD/'assigned.jsonl'):
        bins[r['split']].append((r['file'],r['offset'],r['frames'],r['sha'],r['key']))
    for s in ROLES:
        batch=[]
        total=0
        for item in sorted(bins[s]):
            if batch and total+item[2]>44000:
                yield s,batch
                total=0
                batch=[]
            batch.append(item)
            total+=item[2]
        if batch:yield s,batch


def check_shard(p,batch):
    arr=np.load(p,allow_pickle=False,mmap_mode='r')
    n=sum(t[2] for t in batch)
    check(arr.dtype==np.float32 and arr.shape==(n,137,4),'new shape')
    idx=0
    for _,_,count,digest,k in batch:
        x=arr[idx:idx+count]
        check(hashlib.sha256(x).hexdigest()==digest and np.isfinite(x).all(), 'corrupt output '+k)
        idx+=count
    return n


def repack():
    guard()
    counters=Counter()
    inventory=defaultdict(dict)
    mapping={}
    total=0
    with zipfile.ZipFile(ORIG_ZIP) as z:
        b=z.read('TEST_DATA_MANIFEST.json')
        check(hashlib.sha256(b).hexdigest()=='d7061c9834030b1026ed9eb6efe75a0bebb868208529bc40d85bd0840936b0b2','old source')
        members=json.loads(b)['files']
        last=None
        arr=None
        for role,batch in groups():
            guard()
            folder=(SEALED if role=='test' else DEV)/'shards'
            folder.mkdir(parents=True,exist_ok=True)
            p=folder/f'{role}_{counters[role]:04}.npy'
            counters[role]+=1
            tmp=p.with_suffix('.part')
            frames=sum(t[2] for t in batch)
            if not p.exists():
                with tmp.open('wb') as f:
                    np.lib.format.write_array_header_1_0(f,dict(descr='<f4',fortran_order=False,shape=(frames,137,4)))
                    for name,offset,n,digest,k in batch:
                        if name!=last:
                            arr=None
                            guard()
                            if name.startswith('shards/'):
                                check(name in members,'unknown member')
                                buf=z.read(name)
                                check(hashlib.sha256(buf).hexdigest()==members[name]['sha256'],'input shard')
                                arr=np.load(io.BytesIO(buf),allow_pickle=False)
                                del buf
                            else:
                                check(re.fullmatch(r'shard_\d+-train\.float32\.npy',name),'unsafe file')
                                arr=np.load(ORIG_SHARDS/name,allow_pickle=False,mmap_mode='r')
                            last=name
                        x=arr[offset:offset+n]
                        check(x.dtype==np.float32 and x.shape==(n,137,4) and x.flags.c_contiguous,'source format')
                        check(hashlib.sha256(x).hexdigest()==digest,'source slice')
                        f.write(memoryview(x).cast('B'))
                        del x
                check_shard(tmp,batch)
                tmp.rename(p)
            else:check_shard(p,batch)
            inventory[role][p.name]=sha(p)
            offset=0
            for _,_,n,h,k in batch:
                check(k not in mapping,'duplicate')
                mapping[k]=[role,p.name,offset,n,h]
                offset+=n
            total+=frames
            if sum(counters.values())%15==0:print('REPACK',dict(counters),len(mapping),total,flush=True)
    check(len(mapping)==27230,'clip count')
    tmp=AUD/'positions.part'
    with tmp.open('w',encoding='utf8') as f:
        for k,item in mapping.items():write_line(f,[k,*item])
    tmp.replace(AUD/'positions.jsonl')
    dump(AUD/'arrays.json',dict(split=ALLOC,positions=sha(AUD/'positions.jsonl'),shards=inventory,frames=total))
    print('RAW_PASS',counters,total,len(mapping),flush=True)


if __name__=='__main__':
    repack()
