"""Private recovery exports contain checkpoints and metrics, never the dataset."""
import hashlib
import json
import os
import shutil
import zipfile

from src.utils.cloud_package import file_sha, safe_member


def export_recovery(root, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.writing')
    records = {}
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        points = sorted((root/'checkpoints').rglob('*.pt')) + sorted((root/'checkpoints').rglob('*.pt.previous'))
        if not points:
            raise ValueError('no checkpoint to export')
        for path in points:
            expected = path.with_name(path.name+'.sha256').read_text(encoding='ascii').strip()
            name = safe_member(path.relative_to(root).as_posix())
            digest = hashlib.sha256()
            size = 0
            with path.open('rb') as source, archive.open(name,'w',force_zip64=True) as output:
                for chunk in iter(lambda:source.read(4*1024**2),b''):
                    digest.update(chunk); output.write(chunk); size += len(chunk)
            if digest.hexdigest() != expected:
                raise IOError('checkpoint changed during export; retry snapshot, preserve old recovery')
            records[name] = {'sha256':expected,'bytes':size}
            sidecar_name = name+'.sha256'
            content = (expected+'\n').encode('ascii')
            archive.writestr(sidecar_name,content)
            records[sidecar_name] = {'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)}
        other = [*sorted((root/'checkpoints').rglob('history.csv')),
                 *sorted((root/'reports').glob('CLOUD_*.json')), root/'cloud_training_state.json',
                 root/'configs/base.yaml', root/'configs/training_budget.json']
        for path in other:
            if not path.is_file():continue
            content = path.read_bytes()
            name = safe_member(path.relative_to(root).as_posix())
            archive.writestr(name,content)
            records[name] = {'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)}
        archive.writestr('RECOVERY_MANIFEST.json',json.dumps({'schema':1,'files':records,'test_used':False}))
    digest = file_sha(temporary)
    sidecar = target.with_name(target.name+'.sha256')
    if target.is_file() and sidecar.is_file() and file_sha(target)==sidecar.read_text().strip():
        shutil.copyfile(target,target.with_name(target.name+'.previous'))
        shutil.copyfile(sidecar,target.with_name(target.name+'.previous.sha256'))
    hash_temp = sidecar.with_name(sidecar.name+'.writing')
    hash_temp.write_text(digest+'\n',encoding='ascii')
    os.replace(temporary,target); os.replace(hash_temp,sidecar)
    return digest


def restore_recovery(source, root):
    if any((root/'checkpoints').rglob('*.pt*')):
        raise FileExistsError('never overwrite an existing live run with an input backup')
    if file_sha(source) != source.with_name(source.name+'.sha256').read_text().strip():
        raise ValueError('recovery archive checksum mismatch')
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read('RECOVERY_MANIFEST.json'))
        for name,expected in manifest['files'].items():
            safe_member(name)
            content = archive.read(name)
            if len(content)!=expected['bytes'] or hashlib.sha256(content).hexdigest()!=expected['sha256']:
                raise ValueError('recovery member checksum mismatch')
        for name in manifest['files']:
            if name.startswith('checkpoints/') or name=='cloud_training_state.json':
                destination = root/name
                destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes(archive.read(name))
