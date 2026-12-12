"""Portable private-cloud packaging checks; no dataset decoding or test access."""
import hashlib
import time
from pathlib import PurePosixPath

import psutil


def wait_for_packaging_memory():
    """Pause the current lossless stream, retaining the 512MiB hard floor.

    Use 768MiB headroom to avoid repeated abort/recompress cycles when user
    applications change their memory footprint. Never close those apps.
    """
    started=time.monotonic()
    announced=False
    while True:
        available=psutil.virtual_memory().available/2**20
        if available>=768:
            if announced:print('PACK_RESUMED_RAM',round(available),flush=True)
            return
        if not announced:
            print('PACK_PAUSED_FOR_RAM',round(available),'resume_at_768MiB; hard_floor512',flush=True)
            announced=True
        if time.monotonic()-started>=600:
            raise MemoryError('RAM wait exceeded 10 minutes; original data/checkpoint preserved')
        time.sleep(2)


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_files(base, records):
    for name, expected in records.items():
        safe_member(name)
        path = (base / name).resolve()
        if not path.is_relative_to(base.resolve()) or not path.is_file():
            raise ValueError(f'missing or escaped package member: {name}')
        if path.stat().st_size != expected['bytes'] or file_sha(path) != expected['sha256']:
            raise ValueError(f'package integrity failed: {name}')


def safe_member(name: str) -> str:
    path = PurePosixPath(name)
    parts = tuple(part.lower() for part in path.parts)
    if (not name or path.is_absolute() or path.as_posix() != name or '\\' in name
            or '..' in parts or any(':' in part for part in parts)
            or any(part in ('test', 'tests', 'test.csv', 'kaggle.json') for part in parts)
            or any(part.startswith('.env') or part.endswith(('.pem', '.key')) for part in parts)
            or 'data/raw/' in name.lower()):
        raise ValueError(f'excluded or unsafe package member: {name}')
    return name


def portable_encoding_gate(source: dict, available_hashes: dict, source_sha: str) -> dict:
    required = {'data/splits/train.csv', 'data/splits/validation.csv',
                'data/vocabulary.json', 'data/splits/split_report.json'}
    if source.get('status') != 'PASS' or not required <= available_hashes.keys():
        raise ValueError('portable gate requires the original PASS and train/validation identities')
    verified = {}
    for name, expected in source['inputs'].items():
        if name in available_hashes:
            if available_hashes[name] != expected:
                raise ValueError(f'encoding identity changed before packaging: {name}')
            verified[name] = expected
    if not required <= verified.keys():
        raise ValueError('original audit does not cover the packaged labels')
    return {'status': 'PASS', 'scope': 'train_validation_portable_projection',
            'source_gate_sha256': source_sha, 'effective_gloss_changes': 0,
            'test_tensors_used': False, 'test_targets_packaged': False,
            'inputs': verified,
            'excluded_source_inputs': sorted(set(source['inputs'])-set(verified))}
