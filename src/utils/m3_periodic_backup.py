"""User-approved operational cadence; scientific training sources stay frozen."""
import builtins
import json
import math

from src.utils.cloud_package import file_sha
from src.utils.m3_resume import EpochBackupGate, _atomic_json, _history


class PeriodicEpochBackupGate(EpochBackupGate):
    def __init__(self,*args,interval=5,**kwargs):
        if type(interval) is not int or interval not in (1,5):
            raise ValueError('approved Private backup interval must be1or5')
        super().__init__(*args,**kwargs)
        self.interval=interval;self.local_epoch=None;self.local_digest=None;self.private_digest=None

    def commit(self,epoch,*,force=False):
        try:
            self.protect()
            actual=_history((self.root/'checkpoints/model3/history.csv').read_bytes())
            path=self.root/'checkpoints/model3/last.pt';digest=file_sha(path)
            if actual!=epoch or not 11<=epoch<=50:
                raise ValueError('local checkpoint/history milestone mismatch')
            if path.with_name(path.name+'.sha256').read_text().strip()!=digest:
                raise ValueError('local checkpoint sidecar mismatch')
            if force or epoch%self.interval==0 or epoch==50:
                receipt=super().commit(epoch);self.private_digest=digest
            else:
                if self.verified_epoch is None or not 0<=epoch-self.verified_epoch<self.interval:
                    raise RuntimeError('Private cadence gap exceeded')
                receipt=dict(status='LOCAL_VERIFIED',epoch=epoch,checkpoint_sha256=digest,
                    last_private_epoch=self.verified_epoch,private_interval=self.interval,test_used=False)
                _atomic_json(self.root/f'reports/CLOUD_M3_LOCAL_EPOCH_{epoch:04d}.json',receipt)
            self.local_epoch=epoch;self.local_digest=digest
            return receipt
        except BaseException:
            self.failed=True
            raise

    def current_is_private(self):
        return (self.verified_epoch==self.local_epoch and self.private_digest is not None
                and file_sha(self.root/'checkpoints/model3/last.pt')==self.private_digest)

    def before_epoch(self,epoch):
        if (self.failed or self.local_epoch!=epoch or self.verified_epoch is None
                or not 11<=epoch<50 or not 0<=epoch-self.verified_epoch<self.interval):
            raise RuntimeError('local checkpoint or Private cadence gate not satisfied')
        self.protect()
        if file_sha(self.root/'checkpoints/model3/last.pt')!=self.local_digest:
            raise ValueError('local checkpoint changed after epoch commit')
        if self.deadline is not None and self.clock()>=self.deadline:
            if not self.current_is_private():self.commit(epoch,force=True)
            raise RuntimeError('safe deadline reached; latest checkpoint privately verified')


def install_periodic_epoch_gate(trainer,gate):
    original=trainer.train_epoch;output=getattr(trainer,'print',builtins.print)
    def epoch(*args,**kwargs):
        gate.before_epoch(kwargs['epoch'])
        return original(*args,**kwargs)
    def emit(*args,**kwargs):
        output(*args,**kwargs)
        if len(args)!=1 or not isinstance(args[0],str):return
        try:row=json.loads(args[0])
        except ValueError:return
        if not isinstance(row,dict) or not {'model','epoch','train_loss','val_wer'}<=row.keys():return
        if row['model']!='model3':raise RuntimeError('M3-only epoch hook received another model')
        receipt=gate.commit(row['epoch'])
        if receipt['status']=='REMOTE_VERIFIED':
            output('M3_EPOCH_PRIVATE_VERIFIED',json.dumps(dict(epoch=row['epoch'],version=receipt['version'],
                sha256=receipt['sha256'],private_interval=gate.interval,test_used=False)),flush=True)
        else:
            output('M3_EPOCH_LOCAL_SAVED',json.dumps(receipt),flush=True)
    trainer.train_epoch=epoch;trainer.print=emit


def validate_microbatch_report(report,fingerprint,runtime):
    if (report.get('status')!='PASS' or report.get('runtime')!=runtime
            or report.get('manifest_sha256')!=fingerprint or report.get('test_used') is not False
            or report.get('main_optimizer_updates')!=0):
        raise ValueError('microbatch probe identity/runtime/update gate failed')
    model=report.get('models',{}).get('model3',{});selected=model.get('selected_batch')
    if type(selected) is not int or selected not in (2,4,8,16) or model.get('weights_unchanged') is not True:
        raise ValueError('unverified M3 microbatch')
    row=next((r for r in model.get('candidates',[]) if r.get('batch')==selected),{})
    seconds=row.get('seconds')
    if row.get('passed') is not True or not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds<=0:
        raise ValueError('selected microbatch did not pass the real probe')
    return selected


def install_authorized_microbatch(trainer,selected):
    from src.training.t4_batch_policy import resume_batch
    if selected not in (2,4,8,16):raise ValueError('unverified batch')
    original=trainer.train_epoch;first=[True]
    def epoch(*args,**kwargs):
        if first[0]:
            progress=dict(kwargs.get('progress') or {})
            progress['micro_batch']=resume_batch(selected,progress,True)
            kwargs['progress']=progress;first[0]=False
        return original(*args,**kwargs)
    trainer.train_epoch=epoch
