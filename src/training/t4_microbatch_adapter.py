"""Explicit, identity-checked migration of execution grouping on Kaggle T4."""
import hashlib
import json
from pathlib import Path

import torch

from src.training import checkpoint as original
from src.training.t4_batch_policy import POLICY_NAME, resume_identity, resume_batch

ROOT = Path(__file__).resolve().parents[2]
POLICY_FILES = ('src/training/t4_batch_policy.py',
                'src/training/t4_coalesced_engine.py',
                'src/training/t4_microbatch_adapter.py',
                'configs/t4_execution_v1_compatibility.json')


def policy(root=ROOT):
    return {'name': POLICY_NAME, 'effective_batch': 16,
            'sources': {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                        for name in POLICY_FILES},
            'conformer_padding': 'merge_equal_original_padding_only'}


def approved_previous(root=ROOT):
    return json.loads((root/'configs/t4_execution_v1_compatibility.json').read_text())['approved_previous_policies']


def read_payload(path):
    path = Path(path)
    if not original._valid_pair(path):
        path = path.with_suffix(path.suffix+'.previous')
    if not original._valid_pair(path):
        raise IOError('no verified checkpoint for execution migration')
    return torch.load(path, map_location='cpu', weights_only=False)


def load_checkpoint(path, model, optimizer, scheduler, identity, scaler=None):
    payload = read_payload(path)
    actual = resume_identity(payload['identity'], identity, policy(), approved_previous())
    legacy = actual == identity
    migrating = actual != dict(identity, execution_policy=policy())
    del payload
    restored = original.load_checkpoint(path, model, optimizer, scheduler, actual, scaler)
    restored['_legacy_execution'] = legacy
    restored['_execution_migration'] = migrating
    return restored


def save_checkpoint(path, model, optimizer, scheduler, **kwargs):
    kwargs['identity'] = dict(kwargs['identity'], execution_policy=policy())
    return original.save_checkpoint(path, model, optimizer, scheduler, **kwargs)


def install(trainer, selected):
    from src.training.t4_coalesced_engine import train_epoch
    if selected not in (2, 4, 8, 16):
        raise ValueError('unverified microbatch')
    session = {'first': True, 'migrating': True}

    def load(*args, **kwargs):
        state = load_checkpoint(*args, **kwargs)
        session['migrating'] = state['_execution_migration']
        return state

    def epoch(*args, **kwargs):
        progress = dict(kwargs.get('progress') or {})
        if session['first']:
            progress['micro_batch'] = resume_batch(selected, progress, session['migrating'])
        session['first'] = False
        kwargs['progress'] = progress
        return train_epoch(*args, **kwargs)

    trainer.load_checkpoint = load
    trainer.save_checkpoint = save_checkpoint
    trainer.train_epoch = epoch


def require_profile(root, variant, storage):
    from src.data.dataset import manifest_fingerprint
    report = json.loads((root/'reports/CLOUD_T4_BATCH_PROFILE.json').read_text())
    assert report['status'] == 'PASS' and report['policy'] == policy(root)
    assert report['manifest_sha256'] == manifest_fingerprint(storage)
    assert report['runtime'] == {'torch': torch.__version__, 'cuda': torch.version.cuda,
                                 'cudnn': torch.backends.cudnn.version()}
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'T4' in torch.cuda.get_device_name()
    selected = report['models'][variant]['selected_batch']
    assert selected in (2, 4, 8, 16)
    return selected
