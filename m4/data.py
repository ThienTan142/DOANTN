"""M4 data-only allowlist. No model or source code imported from Kaggle inputs."""
import csv, hashlib, json, os, re, shutil, sys, unicodedata, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

MANIFEST='97b971790272d4551f375b40e3d7461532c123c6d388f6c54622072ce494600c'
REV='6d96303ef5fc4689bc1da627b97a780b6827ae40'
KP='19dab11ad067d136daed8785e2c0796cf734aa6d297d61e7a94f5acba38898f7'
SPLITS={'train':22385,'validation':2799}
def check(ok,msg):
    if not ok: raise ValueError(msg)

def ram():
    if os.name=='nt':
        import ctypes
        buf=(ctypes.c_uint64*8)()
        buf[0]=ctypes.sizeof(buf)
        check(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)),'memory query')
        return buf[2]//2**20
    import psutil
    return psutil.virtual_memory().available//2**20

def guard(floor=512):
    free=ram()
    if free<floor: raise RuntimeError(f'Stop safely: {free} MiB free, need {floor}')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def identity(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def dump(p,obj):
    p=Path(p)
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
    tmp.replace(p)

def allow(name):
    return bool(
        re.fullmatch(r'storage/shards/shard_\d+-train\.float32\.(manifest\.json|npy)',name))

def stage(inp,tmp):
    """Support unpacked private dataset and the original zip. Copy only allowed files."""
    guard()
    matches=[p for p in inp.rglob('PACKAGE_MANIFEST.json') if sha(p)==MANIFEST]
    check(len(matches)<=1,'Duplicate original inputs')
    archive=None
    if matches:
        root=matches[0].parent
        raw=matches[0].read_bytes()
    else:
        zips=list(inp.rglob('DOANTN_KAGGLE_50.zip'))
        check(len(zips)==1,'Attach the private DOANTN_KAGGLE_50 dataset once')
        archive=zipfile.ZipFile(zips[0])
        raw=archive.read('PACKAGE_MANIFEST.json')
    try:
        check(hashlib.sha256(raw).hexdigest()==MANIFEST,'package identity')
        m=json.loads(raw)
        check(m['counts']==SPLITS,'wrong split sizes')
        items=[(n,r) for n,r in m['files'].items() if allow(n)]
        tmp.mkdir(parents=True,exist_ok=True)
        needed=sum(r['bytes'] for n,r in items if not (tmp/n).exists())
        check(shutil.disk_usage(tmp).free>needed+2*2**30,'runtime disk')
        for i,(n,r) in enumerate(items):
            guard()
            p=tmp/n
            if not p.exists() or sha(p)!=r['sha256']:
                p.parent.mkdir(exist_ok=True,parents=True)
                part=p.with_suffix('.part')
                with (archive.open(n) if archive else (root/n).open('rb')) as src, part.open('wb') as dst:
                    shutil.copyfileobj(src,dst,1<<20)
                check(sha(part)==r['sha256'],n)
                part.replace(p)
            if i%25==0: print('Verified data files',i+1,len(items),flush=True)
        return tmp/'storage/shards',tmp/'project/data/splits',m
    finally:
        if archive: archive.close()

def load_raw(r,shards):
    arr=np.load(shards/r['file'],allow_pickle=False,mmap_mode='r')
    start,n=r['offset'],r['frames']
    x=arr[start:start+n].copy()
    check(x.shape==(n,137,4) and x.dtype==np.float32 and hashlib.sha256(x).hexdigest()==r['sha'],'sample digest')
    return x
