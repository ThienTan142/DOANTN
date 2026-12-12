"""Exercise real subprocess lifecycle with a tiny worker, never model inference."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from app.errors import AppError
from app.inputs import Sample
from app.runner import Runner
from app.settings import Settings


@pytest.mark.parametrize('mode,expected',[('success',None),('timeout','INFERENCE_TIMEOUT'),
    ('cancel','REQUEST_CANCELLED'),('bad_result','WORKER_FAILED'),('low_ram','RESOURCE_RAM')])
def test_worker_lifecycle_without_loading_torch(tmp_path,monkeypatch,mode,expected):
    worker=tmp_path/'fixture_worker.py'
    worker.write_text("import json,sys,time\n"
        "if sys.argv[1]=='timeout': time.sleep(30)\n"
        "print(json.dumps({'tokens':'bad'} if sys.argv[1]=='bad_result' else "
        "{'tokens':['FIXTURE'], 'inferenceMs':1.0, 'checkpointSha256':'fixture','device':'cpu'}))\n")
    real_spawn=asyncio.create_subprocess_exec;spawned=[];paths=[]
    async def spawn(*command,**options):
        paths.append(Path(command[command.index('--features')+1]))
        process=await real_spawn(sys.executable,str(worker),mode,**options);spawned.append(process)
        assert options['env']['CUDA_VISIBLE_DEVICES']==''
        return process
    monkeypatch.setattr('app.runner.asyncio.create_subprocess_exec',spawn)
    monkeypatch.setattr('app.runner.psutil.virtual_memory',lambda:SimpleNamespace(available=(400 if mode=='low_ram' else 4096)*2**20))
    class Request:
        async def is_disconnected(self):return mode=='cancel'
    settings=Settings(root=tmp_path,python=sys.executable,timeout=.3)
    sample=Sample(np.zeros((2,137,7),np.float32),{}, {})
    async def invoke():return await Runner().predict(settings,sample,tmp_path/'unused.pt','model1','best','greedy',Request())
    if expected:
        with pytest.raises(AppError) as error:asyncio.run(invoke())
        assert error.value.code==expected
    else:assert asyncio.run(invoke())['tokens']==['FIXTURE']
    assert all(p.returncode is not None for p in spawned)
    assert paths and all(not p.exists() for p in paths)
