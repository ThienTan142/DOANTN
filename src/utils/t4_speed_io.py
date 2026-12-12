"""Bounded deterministic CPU prefetch and crash-safe checkpoint rotation."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil

import psutil


POLICY_NAME='T4_RUNTIME_SPEED_V3'


def cpu_plan(cores=None):
    if cores is None:
        cores=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 2
    return dict(available_cores=cores,threads_per_model=min(4,max(1,(cores-2)//2)),
                prefetch_threads_per_model=1,train_cache_mib=1024,validation_cache_mib=256)


class GroupPrefetch:
    """Only one thread reads a dataset; at most current and next group retained."""
    def __init__(self,dataset,groups,enabled=True,start=0):
        self.dataset,self.groups,self.position=dataset,groups,start
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='doantn-prefetch') if enabled else None
        self.current=None;self.future=None

    def _read(self,index):
        if psutil.virtual_memory().available<768*2**20:raise MemoryError('RAM floor before prefetch')
        result={}
        for i in self.groups[index]:
            if psutil.virtual_memory().available<512*2**20:raise MemoryError('RAM floor during prefetch')
            result[i]=self.dataset[i]
        if psutil.virtual_memory().available<512*2**20:raise MemoryError('RAM floor after prefetch')
        return result

    def __enter__(self):
        if self.position<len(self.groups) and self.pool:self.future=self.pool.submit(self._read,self.position)
        return self

    def take(self,index):
        if self.current is not None and index==self.position-1:return self.current
        if index!=self.position:raise ValueError('prefetch sampler cursor mismatch')
        self.current=self.future.result() if self.future else self._read(index)
        self.position+=1
        self.future=self.pool.submit(self._read,self.position) if self.pool and self.position<len(self.groups) else None
        return self.current

    def __exit__(self,*args):
        if self.future:self.future.cancel()
        if self.pool:self.pool.shutdown(wait=True,cancel_futures=True)
        self.future=self.current=None


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()


def valid(path):
    h=path.with_name(path.name+'.sha256')
    try:return path.is_file() and h.is_file() and digest(path)==h.read_text(encoding='ascii').strip()
    except UnicodeError:return False


def write_hash(path,sha):
    temp=path.with_name(path.name+'.writing')
    with temp.open('w',encoding='ascii') as f:f.write(sha+'\n');f.flush();os.fsync(f.fileno())
    return temp


def commit_file(path,writer):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.writing')
    with temp.open('wb') as f:writer(f);f.flush();os.fsync(f.fileno())
    sha=digest(temp)
    prior=path.with_name(path.name+'.previous')
    sidecar=path.with_name(path.name+'.sha256')
    if valid(path):
        linked=prior.with_name(prior.name+'.linking')
        if linked.exists():linked.unlink()
        try:os.link(path,linked)
        except OSError:
            with path.open('rb') as a,linked.open('wb') as b:
                shutil.copyfileobj(a,b);b.flush();os.fsync(b.fileno())
        old=sidecar.read_text().strip()
        if digest(linked)!=old:raise IOError('previous checkpoint rotation checksum failed')
        prior_h=prior.with_name(prior.name+'.sha256')
        old_h=write_hash(prior_h,old)
        os.replace(linked,prior);os.replace(old_h,prior_h)
    elif path.exists() or sidecar.exists():
        if not valid(prior):raise IOError('no verified current/previous; refuse overwrite')
        # Preserve damaged files exactly like the original checkpoint writer.
        import uuid
        suffix='.unverified.'+uuid.uuid4().hex
        for p in (path,sidecar):
            if p.exists():os.replace(p,p.with_name(p.name+suffix))
    new_h=write_hash(sidecar,sha)
    os.replace(temp,path);os.replace(new_h,sidecar)
    return sha
