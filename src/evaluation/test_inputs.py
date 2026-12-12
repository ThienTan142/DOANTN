"""Approved final-test input checks; no Torch, target reads before authorization."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import zipfile
from src.evaluation.final_test import digest,validate_protocol,selection_fingerprint


def member(root,name):
    if not isinstance(name,str) or '\\' in name or PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:raise ValueError('Unsafe member path')
    p=(Path(root)/name).resolve()
    if not p.is_relative_to(Path(root).resolve()):raise ValueError('Member escapes input root')
    return p


def locate_recovery(root,p):
    """Accept the opaque Private backup format without weakening frozen hashes."""
    validate_protocol(p,execute=True)
    root=Path(root)
    archives=sorted([*root.rglob('DOANTN_RECOVERY.zip'),*root.rglob('DOANTN_RECOVERY.ckpt')])
    folders=sorted(path.parent for path in root.rglob('RECOVERY_MANIFEST.json'))
    candidates=archives+folders
    if len(candidates)!=1:raise ValueError('Attach exactly one final recovery (.zip, .ckpt or extracted), not multiple copies')
    source=candidates[0]
    if source.is_file():
        if digest(source)!=p['recovery_zip_sha256']:raise ValueError('Recovery archive differs from frozen SHA')
    elif digest(source/'RECOVERY_MANIFEST.json')!=p['recovery_manifest_sha256']:
        raise ValueError('Recovery manifest differs from frozen SHA')
    return source


def verify_data(root,p):
    validate_protocol(p,execute=True)
    root=Path(root);path=root/'TEST_DATA_MANIFEST.json';raw=path.read_bytes();m=json.loads(raw)
    if (m.get('schema')!='DOANTN_TEST_DATA_V1' or m.get('selection_fingerprint')!=selection_fingerprint(p)
        or m.get('source_revision')!=p['source_revision'] or m.get('count')!=p['expected_test_count']
        or m.get('feature_contract')!=p['feature_contract']):raise ValueError('Test data package identity/count mismatch')
    if 'test.csv' not in m['files']:raise ValueError('Frozen test CSV is not packaged')
    for name,r in m['files'].items():
        if name!='test.csv' and not (name.startswith('shards/') and name.endswith(('.npy','.manifest.json'))):raise ValueError('Unexpected test data member')
        f=member(root,name)
        if not f.is_file() or f.stat().st_size!=r['bytes'] or digest(f)!=r['sha256']:raise ValueError('Test package checksum mismatch: '+name)
    if digest(root/'test.csv')!=p['identities']['test_csv']:raise ValueError('Frozen test CSV differs')
    records=[]
    for manifest in sorted((root/'shards').glob('*.manifest.json')):
        if manifest.relative_to(root).as_posix() not in m['files']:raise ValueError('Unmanifested compact manifest')
        shard=json.loads(manifest.read_text(encoding='utf-8'))
        if shard['source_revision']!=p['source_revision'] or shard['mapping_sha256']!=p['identities']['keypoint_mapping'] or shard['dtype']!='float32':raise ValueError('Raw137 provenance/dtype mismatch')
        npy=manifest.with_name(manifest.name.replace('.manifest.json','.npy'))
        if shard['samples']:
            if npy.relative_to(root).as_posix() not in m['files'] or digest(npy)!=shard['npy_sha256']:raise ValueError('Compact NPY not verified')
        if any(r['split']!='test' for r in shard['samples']):raise ValueError('Non-test samples in final test package')
        records.extend(shard['samples'])
    if len(records)!=p['expected_test_count'] or len({r['key'] for r in records})!=len(records):raise ValueError('Partial/duplicate test dataset')
    from scripts.audit_dataset import tokenize_gloss
    with (root/'test.csv').open(encoding='utf-8-sig',newline='') as f:
        expected={'train/'+r['Sentence_video_path']:tokenize_gloss(r['Sign_sentence']) for r in csv.DictReader(f)}
    if len(expected)!=len(records) or set(expected)!={r['key'] for r in records}:raise ValueError('Test sample keys differ from frozen split')
    if any(expected[r['key']]!=r['glosses'] for r in records):raise ValueError('Test targets differ from frozen annotation')
    return hashlib.sha256(raw).hexdigest()


def restore_selected_checkpoints(source,work,p):
    validate_protocol(p,execute=True)
    source=Path(source);work=Path(work)
    z=None
    if source.is_file():
        if digest(source)!=p['recovery_zip_sha256']:raise ValueError('Recovery ZIP differs from frozen SHA')
        z=zipfile.ZipFile(source);raw=z.read('RECOVERY_MANIFEST.json')
    else:raw=(source/'RECOVERY_MANIFEST.json').read_bytes()
    try:
        if hashlib.sha256(raw).hexdigest()!=p['recovery_manifest_sha256']:raise ValueError('Recovery manifest SHA differs')
        manifest=json.loads(raw)
        if manifest.get('test_used') is not False:raise ValueError('Expected pre-test training recovery')
        for model,choice in p['models'].items():
            name=f'checkpoints/{model}/best.pt';record=manifest['files'][name]
            if record['sha256']!=choice['checkpoint_sha256']:raise ValueError('Frozen best checkpoint SHA differs')
            target=member(work,name);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if digest(target)!=choice['checkpoint_sha256']:raise ValueError('Existing evaluation checkpoint differs; never overwrite')
                continue
            tmp=target.with_name(target.name+'.writing')
            try:
                with (z.open(name) if z else member(source,name).open('rb')) as a,tmp.open('xb') as b:
                    h=hashlib.sha256();n=0
                    for block in iter(lambda:a.read(4*1024**2),b''):h.update(block);b.write(block);n+=len(block)
                    b.flush();os.fsync(b.fileno())
                if h.hexdigest()!=choice['checkpoint_sha256'] or n!=record['bytes']:raise ValueError('Checkpoint member corrupted')
                os.replace(tmp,target)
            finally:tmp.unlink(missing_ok=True)
    finally:
        if z:z.close()
