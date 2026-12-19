"""Reproducible, allowlisted train/validation package for ModelV1-DirectGloss."""
from pathlib import Path
import json, hashlib, zipfile, shutil, time
from m4.data import guard, check, sha, dump
from scripts.gloss_loader import prepare_suffix
import os
PRIVATE=Path(__file__).resolve().parents[1]/'.state'/'directgloss'
SOURCE_ROOT=Path(os.environ.get('VISIGN_SOURCE_ROOT', PRIVATE/'source'))
ROOT=Path(os.environ.get('VISIGN_DATA_ROOT', PRIVATE/'dataset'))
INDEX=ROOT/'07_spelling_reviewed/development'
SHARDS=ROOT/'03_arrays/development/shards'
OUT=Path(os.environ.get('VISIGN_OUTPUT_ROOT', PRIVATE/'outputs'))
MANIFEST='e72e18d2e4064b128e41c5392cea5e9503bfeac71e2ba4f47d7c8afb28c44736'
FP='4cea618cbf998ba0ab0bb39ee07ae8c62201b2b136be38276a4aee3c08722cd7'
ZIP='MODEL_V1_DIRECTGLOSS_DATA_PRIVATE.zip'

def make():
    guard()
    OUT.mkdir(exist_ok=True)
    tr,va,words,stats=prepare_suffix(INDEX,MANIFEST,SHARDS,False)
    check(stats['fingerprint']==FP,'wrong version')
    check(len(words)==9365 and len(tr)==21778 and len(va)==2722,'counts')
    print('INDEX_PASS',stats,flush=True)
    meta=json.loads((INDEX/'DIRECT_MANIFEST.json').read_bytes())
    files={'DIRECT_MANIFEST.json':MANIFEST,**meta['files'],**{'shards/'+k:v for k,v in meta['shards'].items()}}
    del tr,va,words
    target=OUT/ZIP
    tmp=target.with_suffix('.part')
    check(not target.exists(),'existing delivery, no overwrite')
    check(shutil.disk_usage(OUT).free>12*2**30,'disk')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for i,(name,digest) in enumerate(files.items(),1):
            guard()
            src=SHARDS/Path(name).name if '/' in name else INDEX/name
            check(not src.is_symlink() and src.is_file(),'input')
            h=hashlib.sha256()
            with src.open('rb') as f,z.open(name,'w') as dest:
                while chunk:=f.read(1<<20):
                    h.update(chunk)
                    dest.write(chunk)
            check(h.hexdigest()==digest,'bad digest '+name)
            if i%10==0:print('ARCHIVED',i,len(files),flush=True)
    verify(tmp,files)
    tmp.replace(target)
    digest=sha(target)
    target.with_suffix('.zip.sha256').write_text(digest+'  '+ZIP+'\n',encoding='ascii')
    dump(OUT/'package_qc.json',dict(stats=stats,files=len(files),archive=digest,bytes=target.stat().st_size,readback_sha256=True))
    print('ARCHIVE_PASS',digest,flush=True)

def verify(tmp,files):
    with zipfile.ZipFile(tmp) as z:
        check(len(z.namelist())==len(files) and set(z.namelist())==set(files),'members')
        for i,(name,digest) in enumerate(files.items(),1):
            guard()
            h=hashlib.sha256()
            with z.open(name) as f:
                while chunk:=f.read(1<<20):h.update(chunk)
            check(h.hexdigest()==digest,'readback '+name)
            if i%20==0:print('READ_BACK',i,len(files),flush=True)
if __name__=='__main__':make()
