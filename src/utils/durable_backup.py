"""Verified Private Kaggle snapshots, independent of the training VM filesystem."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

import psutil

from src.utils.cloud_package import file_sha
from src.utils.cloud_recovery import export_recovery, restore_recovery

REMOTE_ARCHIVE_NAME = 'DOANTN_RECOVERY.ckpt'  # Prevent dataset auto-extraction of .zip uploads.


class KaggleBackupStore:
    """Use Kaggle's installed SDK and notebook authentication; never print tokens."""
    def __init__(self):
        import kagglehub
        self.hub = kagglehub

    def metadata(self, handle):
        from kagglehub.clients import build_kaggle_client
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
        request = ApiGetDatasetRequest()
        request.owner_slug, request.dataset_slug = handle.split('/')
        with build_kaggle_client() as client:
            response = client.datasets.dataset_api_client.get_dataset(request)
        if response.ref != handle or response.is_private is not True:
            raise PermissionError('backup destination identity/Private status not verified')
        if type(response.current_version_number) is not int or response.current_version_number < 1:
            raise ValueError('backup version metadata unavailable')
        return response.current_version_number

    def ensure_private(self, handle):
        try:
            self.metadata(handle)
            return
        except Exception as error:
            response = getattr(error, 'response', None)
            code = getattr(response, 'status_code', None) or getattr(error, 'error_code', None)
            if code != 404:
                raise
        # The initial file is nonsensitive. Verify visibility before any checkpoint upload.
        with tempfile.TemporaryDirectory(prefix='doantn-private-probe-') as directory:
            (Path(directory)/'PRIVATE_BACKUP_PROBE.txt').write_text(
                'DOANTN research backup destination; no dataset, model or credentials.')
            self.hub.dataset_upload(handle, directory, version_notes='Private backup destination probe')
        self.wait_for_version(handle, 0)

    def wait_for_version(self, handle, previous):
        deadline = getattr(self,'_readiness_deadline',time.monotonic()+300)
        while True:
            try:
                version = self.metadata(handle)
                if version > previous:
                    return version
            except PermissionError:
                raise
            except Exception as error:
                response=getattr(error,'response',None)
                code=getattr(response,'status_code',None) or getattr(error,'error_code',None)
                if code not in (404,409,502,503):raise
                if time.monotonic() >= deadline:
                    raise
            if time.monotonic() >= deadline:
                raise TimeoutError('remote backup version not ready')
            time.sleep(3)

    def upload(self, handle, source):
        previous = self.metadata(handle)  # Fail before transmitting checkpoints if public.
        self.hub.dataset_upload(handle, str(source), version_notes='Verified DOANTN training recovery')
        self._readiness_deadline=time.monotonic()+300  # Shared metadata/readback readiness budget.
        return self.wait_for_version(handle, previous)

    def download(self, handle, version, destination=None):
        # Kaggle's notebook cache ignores output_dir/force_download. Use the
        # documented HTTP resolver instead, in a new independent directory.
        if destination is None:
            raise ValueError('explicit independent readback directory required')
        destination = Path(destination).resolve()
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise FileExistsError('readback directory must be empty; never clear user files')
        deadline = getattr(self,'_readiness_deadline',time.monotonic()+300)
        attempts = 0
        while True:
            previous = os.environ.get('DISABLE_KAGGLE_CACHE')
            os.environ['DISABLE_KAGGLE_CACHE'] = 'true'
            try:
                result = Path(self.hub.dataset_download(f'{handle}/versions/{version}',
                              force_download=True, output_dir=str(destination))).resolve()
                if not result.is_relative_to(destination):
                    raise ValueError('readback did not use the independent directory')
                return result
            except Exception as error:
                response = getattr(error, 'response', None)
                code = getattr(response, 'status_code', None) or getattr(error, 'error_code', None)
                if code not in (404, 409, 502, 503) or time.monotonic() >= deadline:
                    raise
                attempts += 1
                if attempts == 1 or attempts % 5 == 0:
                    print('KAGGLE_READBACK_WAIT', json.dumps({'version':version,'http_status':code,
                          'retry':attempts,'test_used':False}),flush=True)
                time.sleep(3)
            finally:
                if previous is None:
                    os.environ.pop('DISABLE_KAGGLE_CACHE', None)
                else:
                    os.environ['DISABLE_KAGGLE_CACHE'] = previous


def require_durable_receipt(root, handle, max_age=900):
    receipt = json.loads((root/'reports/CLOUD_DURABLE_BACKUP.json').read_text())
    age = time.time()-receipt['snapshot_unix']
    if (receipt.get('status') != 'REMOTE_VERIFIED' or receipt.get('handle') != handle
            or receipt.get('is_private') is not True or receipt.get('fresh_restore_pass') is not True
            or not 0 <= age < max_age):
        raise RuntimeError('verified Private remote backup missing or stale')
    return receipt


def require_backup_memory():
    if psutil.virtual_memory().available < 512*2**20:
        raise MemoryError('512MiB physical RAM floor during backup')


def publish_recovery(root, handle, *, store=None):
    if len(handle.split('/')) != 2 or any(not p or not all(c.isalnum() or c in '-_' for c in p)
                                         for p in handle.split('/')):
        raise ValueError('expected owner/private-backup-slug')
    store = store or KaggleBackupStore()
    require_backup_memory()
    store.ensure_private(handle)
    # Snapshot membership is the existing explicit checkpoint/report allowlist.
    with tempfile.TemporaryDirectory(prefix='doantn-backup-') as directory:
        stage = Path(directory)/'upload'
        stage.mkdir()
        archive = stage/REMOTE_ARCHIVE_NAME
        snapshot_unix = time.time()
        sha = export_recovery(root, archive)
        version = store.upload(handle, stage)
        if type(version) is not int or version < 1:
            raise ValueError('invalid remote version')
        require_backup_memory()
        remote = store.download(handle, version, Path(directory)/'download').resolve()
        if remote == stage.resolve() or remote.is_relative_to(stage.resolve()):
            raise ValueError('readback must be independent of upload staging')
        restored_archive = remote/archive.name
        if file_sha(restored_archive) != sha:
            raise ValueError('remote recovery checksum mismatch')
        sidecar = restored_archive.with_name(restored_archive.name+'.sha256')
        if sidecar.read_text().strip() != sha:
            raise ValueError('remote recovery sidecar mismatch')
        restored = Path(directory)/'restore-probe'
        require_backup_memory()
        restore_recovery(restored_archive, restored)
        checkpoint_sha256s = {p.relative_to(restored).as_posix(): file_sha(p)
                             for p in (restored/'checkpoints').rglob('*.pt')}
        completed_epochs = {}
        for history in (restored/'checkpoints').rglob('history.csv'):
            with history.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            if rows:
                completed_epochs[history.parent.name] = int(rows[-1]['epoch'])
        receipt = {'schema': 1, 'status': 'REMOTE_VERIFIED', 'handle': handle,
                   'version': version, 'is_private': True, 'sha256': sha,
                   'bytes': restored_archive.stat().st_size,
                   'verified_at': datetime.now(timezone.utc).isoformat(),
                   'verified_unix': time.time(), 'snapshot_unix': snapshot_unix,
                   'fresh_restore_pass': True,
                   'checkpoint_count': len(list((restored/'checkpoints').rglob('*.pt'))),
                   'checkpoint_sha256s': checkpoint_sha256s,
                   'working_checkpoint_files': _checkpoint_files(restored),
                   'completed_epochs': completed_epochs,
                   'test_used': False, 'optimizer_updates_in_backup': 0}
    folder = root/'reports'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'CLOUD_DURABLE_BACKUP.json'
    temporary = path.with_suffix('.writing')
    temporary.write_text(json.dumps(receipt, indent=2)+'\n')
    os.replace(temporary, path)
    return receipt


def _checkpoint_files(root):
    files=set()
    for pattern in ('*.pt','*.pt.previous','history.csv'):
        files.update((Path(root)/'checkpoints').rglob(pattern))
    result={}
    for p in sorted(files):
        if not p.is_file():continue
        digest=file_sha(p)
        if p.name.endswith(('.pt','.pt.previous')):
            if p.with_name(p.name+'.sha256').read_text().strip()!=digest:
                raise ValueError('working checkpoint sidecar mismatch')
        result[p.relative_to(root).as_posix()]=digest
    return result


def verify_existing_recovery(root,handle,*,store=None):
    """Verify an uploaded version after delayed readiness, without uploading again."""
    root=Path(root);store=store or KaggleBackupStore();require_backup_memory()
    version=store.metadata(handle)  # Requires exact identity and Private visibility.
    if type(version) is not int or version<1:raise ValueError('invalid existing backup version')
    expected=_checkpoint_files(root)
    if not expected:raise ValueError('no working checkpoints to compare')
    with tempfile.TemporaryDirectory(prefix='doantn-existing-readback-') as d:
        directory=Path(d);remote=store.download(handle,version,directory/'download')
        archive=Path(remote)/REMOTE_ARCHIVE_NAME
        digest=file_sha(archive)
        if archive.with_name(archive.name+'.sha256').read_text().strip()!=digest:
            raise ValueError('existing remote sidecar mismatch')
        restored=directory/'restore';restore_recovery(archive,restored)
        if _checkpoint_files(restored)!=expected:
            raise ValueError('existing remote checkpoints/history differ from current working state')
        epochs={}
        for history in (restored/'checkpoints').rglob('history.csv'):
            with history.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
            if rows:epochs[history.parent.name]=int(rows[-1]['epoch'])
        points={p.relative_to(restored).as_posix():file_sha(p) for p in (restored/'checkpoints').rglob('*.pt')}
        # Archive creation time is not reconstructed. Record the observed local
        # checkpoint mtime separately from this new readback verification time.
        receipt=dict(schema=1,status='REMOTE_VERIFIED',handle=handle,version=version,is_private=True,
            sha256=digest,bytes=archive.stat().st_size,verified_at=datetime.now(timezone.utc).isoformat(),
            verified_unix=time.time(),snapshot_unix=max(p.stat().st_mtime for p in (root/'checkpoints').rglob('*.pt')),
            snapshot_time_basis='matching_working_checkpoint_mtime; archive creation time unavailable',
            fresh_restore_pass=True,checkpoint_count=len(points),checkpoint_sha256s=points,
            working_checkpoint_files=expected,completed_epochs=epochs,reverified_existing_version=True,
            test_used=False,optimizer_updates_in_backup=0)
    folder=root/'reports';folder.mkdir(exist_ok=True,parents=True)
    path=folder/'CLOUD_DURABLE_BACKUP.json';temporary=path.with_suffix('.writing')
    temporary.write_text(json.dumps(receipt,indent=2)+'\n');os.replace(temporary,path)
    return receipt


def reuse_verified_recovery(root,handle,max_age=900):
    """Reuse only a freshly read-back receipt for byte-identical current state."""
    try:
        receipt=json.loads((Path(root)/'reports/CLOUD_DURABLE_BACKUP.json').read_text())
        age=time.time()-receipt['verified_unix']
        if (receipt.get('status')=='REMOTE_VERIFIED' and receipt.get('handle')==handle
                and receipt.get('is_private') is True and receipt.get('fresh_restore_pass') is True
                and receipt.get('test_used') is False and 0<=age<max_age
                and receipt.get('working_checkpoint_files')==_checkpoint_files(Path(root))):
            return receipt
    except (OSError,ValueError,KeyError,TypeError):pass
    return None


def restore_latest(root, handle, origin_sha, *, store=None):
    """Restore before setup only; preserve, never overwrite, a verified packaged origin."""
    original = root/'checkpoints/model1/last.pt'
    if (not original.is_file() or file_sha(original) != origin_sha
            or (root/'cloud_training_state.json').exists()
            or any(any((root/f'checkpoints/{m}').glob('*')) for m in ('model2', 'model3'))):
        raise FileExistsError('remote restore may only replace the untouched approved origin')
    require_backup_memory()
    store = store or KaggleBackupStore()
    try:
        version = store.metadata(handle)
    except Exception as error:
        response = getattr(error, 'response', None)
        code = getattr(response, 'status_code', None) or getattr(error, 'error_code', None)
        if code == 404:
            return {'status': 'APPROVED_ORIGIN_NO_REMOTE_YET', 'handle': handle,
                    'origin_sha256': origin_sha, 'test_used': False}
        raise
    with tempfile.TemporaryDirectory(prefix='doantn-restore-', dir=root.parent) as directory:
        temporary = Path(directory)
        remote = store.download(handle, version, temporary/'download')
        restored = temporary/'restored'
        archive = remote/REMOTE_ARCHIVE_NAME
        restore_recovery(archive, restored)
        if not (restored/'checkpoints/model1/last.pt').is_file():
            raise ValueError('remote recovery missing M1')
        saved_origin = root.parent/('origin_checkpoints_'+uuid4().hex)
        os.replace(root/'checkpoints', saved_origin)
        try:
            os.replace(restored/'checkpoints', root/'checkpoints')
        except OSError:
            os.replace(saved_origin, root/'checkpoints')
            raise
        state = restored/'cloud_training_state.json'
        if state.is_file():
            (root/state.name).write_bytes(state.read_bytes())
        result = {'status': 'REMOTE_RESTORED', 'handle': handle, 'version': version,
                  'sha256': file_sha(archive), 'preserved_origin': str(saved_origin),
                  'test_used': False}
    (root/'reports').mkdir(parents=True, exist_ok=True)
    (root/'reports/CLOUD_REMOTE_RESTORE.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--handle', required=True)
    parser.add_argument('--restore-latest', action='store_true')
    parser.add_argument('--origin-sha')
    args = parser.parse_args()
    try:
        if args.restore_latest:
            if not args.origin_sha:
                raise ValueError('origin checksum required for safe restore')
            result = restore_latest(args.root, args.handle, args.origin_sha)
        else:
            result = publish_recovery(args.root, args.handle)
        result['kagglehub_version'] = importlib.metadata.version('kagglehub')
        print('RESTORE_CHECK' if args.restore_latest else 'DURABLE_BACKUP_VERIFIED',
              json.dumps(result), flush=True)
    except Exception as error:
        # Third-party errors may contain signed URLs. Preserve a safe error type only.
        print('DURABLE_BACKUP_FAILED', type(error).__name__, flush=True)
        raise SystemExit(2)
