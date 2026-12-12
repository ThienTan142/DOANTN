"""Versioned speed execution; exact prior checkpoint identities remain mandatory."""
import hashlib
import json
from pathlib import Path
import torch
import psutil
from src.training import checkpoint as original
from src.training.t4_microbatch_adapter import read_payload
from src.training.t4_batch_policy import resume_identity,resume_batch
from src.utils.t4_speed_io import POLICY_NAME
from src.utils.feature_cache import CachedCompactDataset

ROOT=Path(__file__).resolve().parents[2]
FILES=('src/training/t4_speed_adapter.py','src/training/t4_speed_engine.py',
       'src/training/t4_speed_checkpoint.py','src/training/t4_speed_validation.py',
       'src/utils/t4_speed_io.py','src/utils/t4_hash_cache.py','configs/t4_speed_prior_policies.json')


def policy(root=ROOT):
    return dict(name=POLICY_NAME,effective_batch=16,checkpoint_attempt_interval=100,
                checkpoint_seconds=120,validation_rule='same_exact_length_only',
                sources={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in FILES})


def previous(root=ROOT):
    return json.loads((root/'configs/t4_speed_prior_policies.json').read_text())['approved_previous_policies']


def load_checkpoint(path,model,optimizer,scheduler,identity,scaler=None):
    state=read_payload(path)
    actual=resume_identity(state['identity'],identity,policy(),previous())
    del state
    return original.load_checkpoint(path,model,optimizer,scheduler,actual,scaler)


def save_checkpoint(path,model,optimizer,scheduler,**kwargs):
    from src.training.t4_speed_checkpoint import save_checkpoint as save
    kwargs['identity']=dict(kwargs['identity'],execution_policy=policy())
    return save(path,model,optimizer,scheduler,**kwargs)


class FastDataset(CachedCompactDataset):
    prefetch_enabled=True
    def __init__(self,root,split,vocab_path,**kwargs):
        from src.utils.t4_hash_cache import VerifiedFileHash
        from src.utils import feature_cache as cache_module
        if not isinstance(cache_module.file_sha,VerifiedFileHash):
            cache_module.file_sha=VerifiedFileHash(cache_module.file_sha)
        mib=1024 if split=='train' and psutil.virtual_memory().available>4*2**30 else 256
        kwargs.setdefault('memory_bytes',mib*2**20)
        super().__init__(root,split,vocab_path,**kwargs)

    def __getitem__(self,index):
        # Linux atomic replacement permits open readers. Windows validation
        # fixtures may transiently deny replacing an open cache file.
        import os,time
        for attempt in range(3):
            try:return super().__getitem__(index)
            except PermissionError:
                if os.name!='nt' or attempt==2:raise
                time.sleep(.02)


def install(trainer,training_batch,validation_batch):
    from src.training import t4_speed_engine as engine
    from src.training.t4_speed_validation import evaluate_dataset,loader_factory
    first=[True]
    def epoch(*args,**kwargs):
        progress=dict(kwargs.get('progress') or {})
        if first[0]:
            # This runtime change does not authorize increasing the training batch.
            progress['micro_batch']=min(training_batch,progress.get('micro_batch',training_batch))
        first[0]=False
        kwargs['progress']=progress
        return engine.train_epoch(*args,**kwargs)
    trainer.load_checkpoint=load_checkpoint
    trainer.save_checkpoint=save_checkpoint
    trainer.train_epoch=epoch
    trainer.CompactDataset=FastDataset
    trainer.DataLoader=loader_factory
    trainer.evaluate=lambda model,loader,device,ids,use_amp=False:evaluate_dataset(
        model,loader.dataset,device,ids,use_amp,validation_batch)
