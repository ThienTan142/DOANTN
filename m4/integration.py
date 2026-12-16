"""Disposable synthetic data only. Restore must reproduce the next optimizer group."""
import tempfile,hashlib
from pathlib import Path
import torch
from .data import check,np,guard,dump,identity
from .engine import Run,restore,schedule,sha,load_pt,edits
from .model import Stream

def fixture(root,device='cpu',*,single_step=False):
    guard()
    root=Path(root)
    shards=root/'shards'
    shards.mkdir()
    rs=[]
    rng=np.random.default_rng(123)
    for i in range(20):
        x=rng.normal(size=(16+i%4,137,4)).astype('f')
        x[:,:,3]=1.
        name=f'{i}.npy'
        np.save(shards/name,x)
        rs.append(dict(frames=len(x),key=str(i),offset=0,file=name,weight=1.,tokens=('a','b' if i<19 else 'other'),
                       sha=hashlib.sha256(x).hexdigest()))
    cfg=dict(seed=42,cap=1,micro=4,lr=.0003)
    vocab=['a','b']
    stats=dict(validation_tokens=6,fingerprint=identity(rs))
    def make(tag):
        out=root/tag/'M4'
        out.mkdir(parents=True)
        for filename,obj in [('config',cfg),('dataset',stats),('vocab',vocab)]:dump(out/(filename+'.json'),obj)
        return Run(rs[:17],rs[17:],vocab,stats,shards,out,device,cfg)
    a=make('first')
    batches=schedule(a.train,1)
    check(sum(len(b) for b,_ in batches)==17,'budget')
    check(edits(['a','a'],['a'])==(1,0,1,0),'WER deletion')
    a.order=identity(batches)
    a.update(*batches[0])
    a.cursor=1
    a.save()
    a.update(*batches[1])
    expected=a.net.head.weight.detach().clone()
    del a
    guard()
    b=make('new')
    restore(root/'first',b.out)
    b.resume()
    check(b.cursor==1 and b.epoch==1,'resume failed')
    if single_step:
        # Isolated unit test on one synthetic group only. No epoch driver.
        guard()
        b.update(*batches[b.cursor])
        b.cursor+=1
        # Simulate a stop after the last optimizer group and before validation.
        b.save()
        b.resume()
        b.fit(1,300)
        check(b.epoch==2 and len(b.hist)==1,'validation-only resume failed')
    else:
        b.fit(1,300)
        check(b.epoch==2,'failed to finish fixture')
    torch.testing.assert_close(b.net.head.weight,expected,atol=0 if device=='cpu' else 5e-5,rtol=0 if device=='cpu' else 1e-4)
    r=b.evaluate()
    check(r['stream']['oov']['clips']==1 and r['stream']['all']['N']==6,'OOV scoring')
    p=b.out/'latest.pt'
    p.with_suffix('.sha256').write_text('bad')
    try:load_pt(p)
    except ValueError:pass
    else:raise AssertionError('bad checksum accepted')
    print('SYNTHETIC_RESUME_AND_EVAL_PASS',device,'single_step',single_step)

def test_roundtrip():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temp:fixture(temp)

if __name__=='__main__':test_roundtrip()
