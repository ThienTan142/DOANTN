"""Opt-in two-T4 runtime speed plan, retaining original scientific trainer."""
import json
import os
from pathlib import Path
import signal
import sys
import torch

from scripts import train
from src.training.t4_speed_adapter import policy,install
from src.training.t4_speed_engine import request_stop
from src.utils.t4_speed_io import cpu_plan
from src.data.dataset import manifest_fingerprint
from src.utils.cloud_package import file_sha


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];variant=sys.argv[1]
    storage=Path(sys.argv[sys.argv.index('--storage-root')+1])
    report=json.loads((root/'reports/CLOUD_T4_SPEED_PROFILE.json').read_text())
    assert report['status']=='PASS' and report['policy']==policy(root)
    assert report['manifest_sha256']==manifest_fingerprint(storage)
    assert report['runtime']==dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name()
    cache=json.loads((root/'reports/CLOUD_CACHE_PARITY.json').read_text())
    assert cache['status']=='PASS' and cache['cache_source_sha256']==file_sha(root/'src/utils/feature_cache.py')
    plan=cpu_plan();torch.set_num_threads(plan['threads_per_model'])
    model=report['models'][variant]
    signal.signal(signal.SIGTERM,request_stop)
    install(train,model['training_batch'],model['validation_batch'])
    print('T4_RUNTIME_SPEED_START',json.dumps(dict(model=variant,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
          cpu=plan,train_batch=model['training_batch'],validation_batch=model['validation_batch'],
          checkpoint_every_attempts=100,checkpoint_max_seconds=120,effective_batch=16,
          max_total_epochs=50,test_used=False)),flush=True)
    train.main()
