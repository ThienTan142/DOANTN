"""Small evaluation-only recovery archive; no datasets, weights or optimizer state."""
import hashlib
import json
import os
from pathlib import Path
import zipfile
from src.evaluation.final_test import digest,atomic_json
from src.evaluation.test_inputs import member


def snapshot(output):
    output=Path(output);target=output.parent/'DOANTN_FINAL_TEST_PROGRESS.zip';tmp=target.with_suffix('.writing')
    records={}
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for path in sorted(output.rglob('*')):
            if not path.is_file() or path.suffix not in ('.json','.jsonl','.csv','.bin'):continue
            name=path.relative_to(output).as_posix()
            if path.stat().st_size>128*1024**2:raise ValueError('Unexpected evaluation artifact size')
            body=path.read_bytes();z.writestr(name,body);records[name]=dict(bytes=len(body),sha256=hashlib.sha256(body).hexdigest())
        z.writestr('RESULTS_ARCHIVE_MANIFEST.json',json.dumps(dict(schema='DOANTN_TEST_RESULTS_V1',files=records,test_used=True,contains_checkpoints=False)))
    sha=digest(tmp);os.replace(tmp,target)
    sidecar=target.with_name(target.name+'.sha256');temporary=sidecar.with_suffix('.writing')
    temporary.write_text(sha+'\n',encoding='ascii');os.replace(temporary,sidecar)
    print('TEST_PROGRESS_SAVED',str(target),sha,flush=True)
    return sha


def restore(source,output,protocol_sha256):
    source=Path(source);output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError('Never overwrite existing evaluation outputs')
    z=None
    if source.is_file():
        if digest(source)!=source.with_name(source.name+'.sha256').read_text().strip():raise ValueError('Results archive SHA mismatch')
        z=zipfile.ZipFile(source);raw=z.read('RESULTS_ARCHIVE_MANIFEST.json')
    else:raw=(source/'RESULTS_ARCHIVE_MANIFEST.json').read_bytes()
    try:
        manifest=json.loads(raw)
        if manifest.get('schema')!='DOANTN_TEST_RESULTS_V1' or manifest.get('contains_checkpoints') is not False:raise ValueError('Wrong output archive')
        bodies={}
        for name,r in manifest['files'].items():
            member(output,name)
            if r['bytes']>128*1024**2:raise ValueError('Oversized result')
            body=z.read(name) if z else member(source,name).read_bytes()
            if len(body)!=r['bytes'] or hashlib.sha256(body).hexdigest()!=r['sha256']:raise ValueError('Result member SHA mismatch')
            bodies[name]=body
        if json.loads(bodies['RUN_BINDING.json'])['protocol_sha256']!=protocol_sha256:raise ValueError('Results belong to a different frozen protocol')
        for name,body in bodies.items():
            p=member(output,name);p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as f:f.write(body)
    finally:
        if z:z.close()
