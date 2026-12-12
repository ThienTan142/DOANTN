"""Standard-library-only, fail-closed transfer into a fresh Kaggle batch run."""
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import shutil
from contextlib import contextmanager
import zipfile


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()


def safe(name):
    p=PurePosixPath(name)
    if (p.is_absolute() or p.as_posix()!=name or '..' in p.parts or '\\' in name or ':' in name
            or any(part.lower()=='test' for part in p.parts)):
        raise ValueError('Unsafe recovery member')
    if not (name.startswith(('checkpoints/','reports/CLOUD_','configs/')) or name=='cloud_training_state.json'):
        raise ValueError('Unexpected recovery content; dataset/test must not be transferred here')
    return name


@contextmanager
def member(bundle,name):
    safe(name)
    if bundle['kind']=='archive':
        with zipfile.ZipFile(bundle['location']) as z:
            with z.open(name) as f:yield f
    else:
        root=bundle['location'].resolve();p=(root/name).resolve()
        if not p.is_relative_to(root):raise ValueError('Escaped extracted recovery root')
        with p.open('rb') as f:yield f


def verify_member(bundle,name,record):
    h=hashlib.sha256();size=0
    with member(bundle,name) as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b);size+=len(b)
    if size!=record['bytes'] or h.hexdigest()!=record['sha256']:
        raise ValueError('Recovery member checksum mismatch: '+name)


def find_bundle(input_root,package_identity):
    receipts=list(Path(input_root).rglob('DOANTN_OVERNIGHT_RESUME.json'))
    if len(receipts)!=1:raise ValueError('Attach exactly one latest Private overnight recovery dataset')
    r=json.loads(receipts[0].read_text());base=receipts[0].parent
    if (r.get('schema')!='DOANTN_OVERNIGHT_RESUME_V1' or r.get('test_used') is not False
            or r.get('package_identity')!=package_identity or not {'model1','model2'}<=r.get('models',{}).keys()):
        raise ValueError('Receipt missing M1/M2 or incompatible data identity')
    for model,state in r['models'].items():
        for key in ('global_update','completed_epochs','next_batch'):
            if type(state.get(key)) is not int or state[key]<0:raise ValueError('Invalid saved progress counter')
        if state['completed_epochs']>50:raise ValueError('Snapshot exceeds approved total epoch budget')
    hashes=list(base.rglob('DOANTN_RECOVERY.zip.sha256'))
    if len(hashes)!=1 or hashes[0].read_text().strip()!=r['archive_sha256']:
        raise ValueError('Missing or mismatched archive SHA sidecar')
    archives=[p for p in base.rglob('DOANTN_RECOVERY.zip') if sha(p)==r['archive_sha256']]
    if len(archives)>1:raise ValueError('Duplicate recovery archives; attach only one source')
    if archives:
        with zipfile.ZipFile(archives[0]) as z:content=z.read('RECOVERY_MANIFEST.json')
        bundle=dict(kind='archive',location=archives[0])
    else:
        manifests=[p for p in base.rglob('RECOVERY_MANIFEST.json') if sha(p)==r['recovery_manifest_sha256']]
        if len(manifests)!=1:raise ValueError('Recovery ZIP or verified auto-extracted contents not found')
        content=manifests[0].read_bytes();bundle=dict(kind='directory',location=manifests[0].parent)
    if hashlib.sha256(content).hexdigest()!=r['recovery_manifest_sha256']:
        raise ValueError('Recovery manifest does not match saved receipt')
    manifest=json.loads(content)
    if manifest.get('test_used') is not False:raise ValueError('Test lock declaration absent')
    bundle.update(manifest=manifest,receipt=r)
    for name,record in manifest['files'].items():verify_member(bundle,name,record)
    for model,expected in r['models'].items():
        if model not in ('model1','model2','model3'):raise ValueError('Unknown model in receipt')
        record=manifest['files'].get(f'checkpoints/{model}/last.pt',{})
        if record.get('sha256')!=expected['sha256']:raise ValueError('Latest checkpoint is not the recorded snapshot')
    return bundle


def restore_bundle(bundle,root):
    root=Path(root).resolve()
    if any((root/'checkpoints').rglob('*.pt*')):raise FileExistsError('Fresh batch runtime required; never overwrite a live run')
    reports={'reports/CLOUD_T4_BATCH_PROFILE.json','reports/CLOUD_SPEED_TESTS.json','reports/CLOUD_CACHE_PARITY.json'}
    for name,record in bundle['manifest']['files'].items():
        if not (name.startswith('checkpoints/') or name=='cloud_training_state.json' or name in reports):continue
        safe(name);target=(root/name).resolve()
        if not target.is_relative_to(root):raise ValueError('Escaped restoration path')
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.restoring')
        with member(bundle,name) as a,temporary.open('wb') as b:
            shutil.copyfileobj(a,b,length=4*1024**2);b.flush();os.fsync(b.fileno())
        if temporary.stat().st_size!=record['bytes'] or sha(temporary)!=record['sha256']:
            raise ValueError('Restoration checksum mismatch')
        os.replace(temporary,target)
    for model,expected in bundle['receipt']['models'].items():
        if sha(root/f'checkpoints/{model}/last.pt')!=expected['sha256']:raise ValueError('Latest checkpoint changed during restore')


def check_preflight(proof,receipt):
    if proof.get('status')!='PASS':raise ValueError('Strict preflight did not pass')
    for model,expected in receipt['models'].items():
        actual=proof.get('models',{}).get(model,{}).get('checkpoint',{})
        if actual.get('status')!='STRICT_RESTORE_PASS':raise ValueError(model+' must resume, never initialize')
        for key in ('global_update','completed_epochs','next_batch'):
            if actual.get(key)!=expected[key]:raise ValueError(model+' resume counter mismatch: '+key)
