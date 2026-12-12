"""Export one authorized train/validation sample without Torch or test access."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import numpy as np
import psutil
from src.data.compact import materialize_features


def export(storage,split,index,output):
    if split not in ('train','validation'):raise ValueError('test locked')
    if index<0:raise ValueError('index must be nonnegative')
    if output.exists():raise FileExistsError('Choose a new output path; existing files are preserved')
    records=[]
    for manifest_path in sorted(storage.glob('shards/*.manifest.json')):
        m=json.loads(manifest_path.read_text(encoding='utf-8'))
        for row in m['samples']:
            if row['split']==split:
                records.append((row,manifest_path,m['sample_sha256'][row['key']]))
    records.sort(key=lambda x:x[0]['key'])
    if index>=len(records):raise ValueError('sample index outside split')
    row,path,expected=records[index]
    raw=np.load(path.with_name(path.name.replace('.manifest.json','.npy')),mmap_mode='r',allow_pickle=False)
    compact=np.asarray(raw[row['frame_offset']:row['frame_offset']+row['frames']]).copy();del raw
    if hashlib.sha256(compact.tobytes(order='C')).hexdigest()!=expected:raise IOError('Compact sample checksum mismatch')
    features=materialize_features(compact)
    if len(features)>1200:raise ValueError('Sample exceeds web frame limit; choose another sample')
    output.parent.mkdir(parents=True,exist_ok=True);temp=output.with_name(output.name+'.writing')
    with temp.open('wb') as f:
        np.savez_compressed(f,features=features,split=np.array(split));f.flush();os.fsync(f.fileno())
    os.replace(temp,output)
    return dict(sourceKey=row['key'],split=split,frames=len(features),featureContract='TRIVIS_137_V1',
                file=str(output),containsTargets=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--storage-root',type=Path,required=True)
    p.add_argument('--split',choices=('train','validation'),default='train');p.add_argument('--index',type=int,default=0)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if psutil.virtual_memory().available<768*2**20:raise SystemExit('RAM guard: cần768MiB để xuất mẫu')
    print(json.dumps(export(a.storage_root,a.split,a.index,a.output),ensure_ascii=False,indent=2))
