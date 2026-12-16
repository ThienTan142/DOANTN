"""Exercise delivered notebook cells locally. No real updates and no mock claim of T4 verification."""
from scripts.direct25_package import OUT, ZIP, guard, check, sha, dump, json
from pathlib import Path
import tempfile, gc, sys, time, shutil

def check_delivery():
    guard(1500)
    import torch
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='dg25-verify-') as d:
        tmp=Path(d)
        check(shutil.disk_usage(tmp).free>13*2**30,'temp drive')
        checks={}
        for mode in ('START','RESUME'):
            p=OUT/('ModelV1_DirectGloss_25_'+mode+'_PRIVATE.ipynb')
            nb=json.loads(p.read_bytes())
            cells=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
            check(mode in cells[0] and 'torch.cuda.is_available()' in cells[0] and 'T4' in cells[0],'GPU gate')
            work=tmp/(mode+'-working')
            work.mkdir()
            env=dict(Path=Path,torch=torch,sys=sys,hashlib=__import__('hashlib'),json=json,tempfile=tempfile,importlib=__import__('importlib'),
                     contextlib=__import__('contextlib'),gc=gc,MODE=mode,WORK=work,TMP=tmp,INPUT=OUT if mode=='START' else tmp/'START-working',
                     RUN_TRAINING=False,FINISHED=False,STOP_AFTER_EPOCH=25,BUDGET_HOURS=9,START_TIME=time.monotonic())
            exec(cells[1].replace("smoke(9366,'cuda')","smoke(9366,'cpu')"),env)
            if mode=='START':
                exec(cells[2],env)
                records={k:env[k] for k in ('TRAIN','VAL','STATS','SHARDS','VOCAB','DATA_OK')}
            else:
                env.update(records)
            exec(cells[3].replace("OUT,'cuda',CFG","OUT,'cpu',CFG"),env)
            for c in cells[4:]:exec(c,env)
            run=env['run']
            check(run.steps==0 and run.epoch==1 and not run.opt.state and not run.hist,'unexpected execution')
            run.save()
            env['FINISHED']=True
            exec(cells[5],env)
            check(sha(env['ARCHIVE'])==env['ARCHIVE'].with_suffix('.sha256').read_text(),'checksum')
            checks[p.name]=sha(p)
            del run,env
            gc.collect()
        print('BOTH_NOTEBOOKS_CPU_PASS',checks)
        dump(OUT/'notebook_checks.json',dict(notebooks=checks,local_device='cpu',t4='PENDING_ON_KAGGLE',
              raw_checks=24500,archive_loader='PASS',start_resume='PASS',updates_real=0,test_used=False))
if __name__=='__main__':check_delivery()
