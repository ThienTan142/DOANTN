"""Copy an explicitly selected trusted recovery checkpoint into app-only storage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile
import tempfile
from app.settings import ROOT,MODELS


def import_model(recovery,model,kind,destination):
    if model not in MODELS or kind not in ('best','latest'):raise ValueError('Invalid model or checkpoint kind')
    expected=recovery.with_name(recovery.name+'.sha256').read_text(encoding='ascii').strip()
    h=hashlib.sha256()
    with recovery.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    if h.hexdigest()!=expected:raise ValueError('Recovery SHA mismatch')
    leaf='best.pt' if kind=='best' else 'last.pt'
    target=destination/model/leaf
    sidecar=target.with_name(target.name+'.sha256')
    if target.exists() or sidecar.exists():raise FileExistsError('Destination checkpoint already exists; choose another app model directory')
    with zipfile.ZipFile(recovery) as z:
        manifest=json.loads(z.read('RECOVERY_MANIFEST.json'))
        if manifest.get('test_used') is not False:raise ValueError('Invalid recovery test-lock declaration')
        name=f'checkpoints/{model}/{leaf}';record=manifest['files'].get(name)
        if not record:raise ValueError('Requested model checkpoint absent from recovery')
        if z.namelist().count(name)!=1:raise ValueError('Duplicate checkpoint member')
        target.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.import-',dir=target.parent) as temporary:
            temp=Path(temporary)/leaf;hash_temp=Path(temporary)/'sha256'
            h=hashlib.sha256();size=0
            with z.open(name) as a,temp.open('wb') as b:
                for data in iter(lambda:a.read(4*1024**2),b''):h.update(data);b.write(data);size+=len(data)
                b.flush();os.fsync(b.fileno())
            if size!=record['bytes'] or h.hexdigest()!=record['sha256']:raise ValueError('Checkpoint member checksum mismatch')
            hash_temp.write_text(record['sha256']+'\n',encoding='ascii')
            # Same-filesystem hard link publishes complete files without replacing
            # an existing checkpoint, even if two imports race.
            os.link(temp,target);os.link(hash_temp,sidecar)
    return dict(modelId=model,kind=kind,sha256=record['sha256'],appModelRoot=str(destination),
                status='COPIED_NOT_YET_INFERENCE_VERIFIED')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--recovery',type=Path,required=True)
    p.add_argument('--model',choices=tuple(MODELS),required=True);p.add_argument('--kind',choices=('best','latest'),default='best')
    p.add_argument('--destination',type=Path,default=ROOT/'.state/web/models');a=p.parse_args()
    print(json.dumps(import_model(a.recovery,a.model,a.kind,a.destination),ensure_ascii=False,indent=2))
