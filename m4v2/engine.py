"""Single-device M4 training, resumable at optimizer boundaries. No test loader."""
import json, math, random, time, zipfile, shutil
from collections import Counter
from pathlib import Path
import torch
from torch.nn import functional as F
from .data import np, guard, check, sha, identity, dump, load_raw, ram
from .codec import GlossStream, decode, INVALID
from .model import M4, Features, emit, Stream

def schedule(train,epoch,seed=42):
    rng=random.Random(epoch+seed)
    ids=list(range(len(train)))
    rng.shuffle(ids)
    n=round(.30*len(ids))
    if n:ids[-n:]=rng.choices(range(len(train)),weights=[r['weight'] for r in train],k=n)
    rng.shuffle(ids)
    batches=[]
    for i in range(0,len(ids),128):
        ordered=sorted(ids[i:i+128],key=lambda j:train[j]['frames'])
        batches.extend(ordered[j:j+16] for j in range(0,len(ordered),16))
    rng.shuffle(batches)
    return [(b,rng.choice([12,15,18])) for b in batches]

def edits(ref,hyp):
    prev=[(j,0,0,j) for j in range(len(hyp)+1)]
    for i,x in enumerate(ref,1):
        row=[(i,0,i,0)]
        for j,y in enumerate(hyp,1):
            a,b,c=prev[j-1],prev[j],row[-1]
            row.append(a if x==y else min((a[0]+1,a[1]+1,a[2],a[3]),(b[0]+1,b[1],b[2]+1,b[3]),(c[0]+1,c[1],c[2],c[3]+1)))
        prev=row
    return prev[-1]

def score(c,ref,hyp):
    errors,s,d,i=edits(ref,hyp)
    c.update(dict(errors=errors,S=s,D=d,I=i,N=len(ref),clips=1,correct=int(not errors),empty=int(not hyp),invalid_fragments=hyp.count(INVALID)))
def result(c):
    return dict(**c,wer=c['errors']/c['N'],exact=c['correct']/c['clips'])

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def save_pt(p,payload):
    temp=p.with_suffix('.part')
    torch.save(payload,temp)
    checksum=sha(temp)
    temp.replace(p)
    p.with_suffix('.sha256').write_text(checksum)

def load_pt(p):
    check(sha(p)==p.with_suffix('.sha256').read_text().strip(),'checkpoint checksum')
    return torch.load(p,map_location='cpu',weights_only=True)

def pack(out):
    # One immutable recovery point per notebook output version. A local file is not a remote backup.
    target=out.parent/'M4_V21_RECOVERY.zip'
    temp=target.with_suffix('.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_STORED) as z:
        for name in ('latest.pt','latest.sha256','best.pt','best.sha256','history.json','vocab.json','dataset.json','config.json'):
            if (out/name).exists():z.write(out/name,name)
    with zipfile.ZipFile(temp) as z:check(z.testzip() is None,'CRC')
    h=sha(temp)
    temp.replace(target)
    target.with_suffix('.sha256').write_text(h)
    print('OUTPUT_READY',target,h,flush=True)

def restore(inp,out):
    matches=list(inp.rglob('M4_V21_RECOVERY.zip'))
    if not matches:
        # Previous Kaggle Notebook Output may expose just the unpacked files.
        dirs=[p.parent for p in inp.rglob('latest.pt') if p.parent.name=='M4_V21_BPE2048' and (p.parent/'config.json').is_file()]
        check(len(dirs)==1,'RESUME requires exactly one private M4-V2.1 output. No fresh training.')
        src=dirs[0]
        for name in ('vocab.json','dataset.json','config.json'):
            check((src/name).read_bytes()==(out/name).read_bytes(),'restore identity '+name)
        for name in ('best.pt','best.sha256','history.json','latest.pt','latest.sha256'):
            if (src/name).is_file():shutil.copyfile(src/name,out/name)
        return
    check(len(matches)==1,'Attach exactly one previous M4-V2.1 private output with original M4_V21_RECOVERY.zip')
    src=matches[0]
    check(sha(src)==src.with_suffix('.sha256').read_text().strip(),'recovery hash mismatch')
    with zipfile.ZipFile(src) as z:
        check(z.testzip() is None and 'latest.pt' in z.namelist(),'damaged recovery')
        for name in ('vocab.json','dataset.json','config.json'):
            check(z.read(name)==(out/name).read_bytes(),'input mismatch '+name)
        for name in ('best.pt','best.sha256','history.json','latest.pt','latest.sha256'):
            if name in z.namelist():
                with z.open(name) as f,(out/name).open('wb') as g:shutil.copyfileobj(f,g,1<<20)

class Run:
    def __init__(self,train,val,vocab,stats,shards,out,device,config):
        self.train,self.val,self.vocab,self.stats=train,val,vocab,stats
        self.shards,self.out,self.device,self.cfg=shards,out,device,config
        self.glosses={t for r in train for t in r['tokens']}
        self.binding=identity([config,stats['fingerprint'],vocab])
        self.amp=device=='cuda'
        seed_all(config['seed'])
        self.net=M4(len(vocab)+1).to(device)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=config['lr'],weight_decay=.01)
        self.scaler=torch.amp.GradScaler('cuda',enabled=self.amp)
        self.epoch,self.cursor,self.steps,self.skipped=1,0,0,0
        self.hist=[]
        self.total=Counter()
        self.best=float('inf')
        self.elapsed=0.
        self.order=None
    def save(self):
        save_pt(self.out/'latest.pt',dict(binding=self.binding,weights=self.net.state_dict(),optimizer=self.opt.state_dict(),
              scaler=self.scaler.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if self.amp else None,
              epoch=self.epoch,cursor=self.cursor,steps=self.steps,skipped=self.skipped,
              total=dict(self.total),best=self.best,history=self.hist,elapsed=self.elapsed,order=self.order))
        dump(self.out/'history.json',self.hist)
        pack(self.out)
    def resume(self):
        p=load_pt(self.out/'latest.pt')
        check(p['binding']==self.binding and (p['cuda'] is not None)==self.amp,'different run')
        self.net.load_state_dict(p['weights'],strict=True)
        self.opt.load_state_dict(p['optimizer'])
        self.scaler.load_state_dict(p['scaler'])
        torch.set_rng_state(p['rng'])
        if self.amp:torch.cuda.set_rng_state(p['cuda'])
        for key in ('epoch','cursor','steps','skipped','best','elapsed','order'):setattr(self,key,p[key])
        self.total=Counter(p['total'])
        self.hist=p['history']
        check(json.loads((self.out/'history.json').read_bytes())==self.hist,'history mismatch')
        batches=schedule(self.train,self.epoch,self.cfg['seed'])
        check(0<=self.cursor<=len(batches) and
              (self.order==identity(batches) or (self.order is None and self.cursor==0)),'cursor')
        check(self.total['clips']==sum(len(b) for b,_ in batches[:self.cursor]),'exposure')
        check(self.steps+self.skipped==(self.epoch-1)*len(batches)+self.cursor,'update count')
        check(len(self.hist)==self.epoch-1 and 1<=self.epoch<=self.cfg['cap']+1,'progress')
        if self.hist:
            best=load_pt(self.out/'best.pt')
            check(best['binding']==self.binding and best['wer']==self.best,'best mismatch')
        print('M4_V21_RESUME',self.epoch,'next group',self.cursor,'updates',self.steps,flush=True)
    def batch(self,rs):
        lens=[r['frames'] for r in rs]
        x=np.zeros((len(rs),max(lens),137,7),dtype=np.float32)
        for j,r in enumerate(rs):
            x[j,:lens[j]]=Features().push(load_raw(r,self.shards))
        return torch.from_numpy(x).to(self.device),torch.tensor(lens,device=self.device)
    def update(self,indices,chunk):
        cfg=self.cfg
        horizon=math.ceil(len(self.train)/16)*cfg['cap']
        warm=min(500,max(1,horizon//10))
        # Analytical schedule depends only on the successful update counter preserved in latest.
        scale=min(1.,(self.steps+1)/warm)*(.1+.9*(1+math.cos(math.pi*self.steps/horizon))/2)
        for g in self.opt.param_groups:g['lr']=cfg['lr']*scale
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        micro=cfg['micro']
        c=Counter()
        for start in range(0,len(indices),micro):
            rs=[self.train[i] for i in indices[start:start+micro]]
            x,l=self.batch(rs)
            ids=[i for r in rs for i in r['target_ids']]
            target=torch.tensor(ids,dtype=torch.long,device=self.device)
            with torch.autocast(device_type=self.device,dtype=torch.float16,enabled=self.amp):
                logits=self.net(x,l,chunk)
            lengths=torch.tensor([len(r['target_ids']) for r in rs])
            loss=F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),target,l.cpu(),lengths,
                            blank=0,reduction='mean',zero_infinity=False)
            check(torch.isfinite(loss).item(),'invalid CTC')
            self.scaler.scale(loss*(len(rs)/len(indices))).backward()
            c['loss']+=loss.item()*len(rs)
            for r,path in zip(rs,logits.detach().argmax(-1).tolist()):
                hyp=[]
                emit(path[:r['frames']],0,hyp)
                score(c,r['tokens'],decode(hyp,self.vocab))
            del logits,loss
        self.scaler.unscale_(self.opt)
        norm=torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=not self.amp)
        old=self.scaler.get_scale()
        self.scaler.step(self.opt)
        self.scaler.update()
        if self.scaler.get_scale()<old:self.skipped+=1
        else:self.steps+=1
        self.total.update(c)
        return float(norm)
    @torch.no_grad()
    def validate(self):
        self.net.eval()
        c=Counter()
        ordered=sorted(self.val,key=lambda r:r['frames'])
        for i in range(0,len(ordered),4):
            guard()
            rs=ordered[i:i+4]
            x,l=self.batch(rs)
            y=self.net(x,l,15)
            check(torch.isfinite(y).all().item(),'validation logits')
            for r,path in zip(rs,y.argmax(-1).tolist()):
                ids=[]
                emit(path[:r['frames']],0,ids)
                score(c,r['tokens'],decode(ids,self.vocab))
        check(c['N']==self.stats['validation_tokens'],'validation coverage')
        return result(c)
    def fit(self,epochs,seconds):
        check(not getattr(self,'evaluated',False),'Reload latest before training after evaluation')
        start=time.monotonic()
        cfg=self.cfg
        until=min(cfg['cap'],self.epoch+epochs-1)
        while self.epoch<=until:
            batches=schedule(self.train,self.epoch,cfg['seed'])
            h=identity(batches)
            check((self.order is None and self.cursor==0 or h==self.order) and 0<=self.cursor<=len(batches),'schedule')
            self.order=h
            print('TRAIN M4-V2.1',self.epoch,len(batches),'groups, starting',self.cursor,flush=True)
            while self.cursor<len(batches):
                if time.monotonic()-start>=seconds or ram()<1024:
                    self.save()
                    print('SAFE_PAUSE',self.epoch,self.cursor,flush=True)
                    return
                tic=time.monotonic()
                norm=self.update(*batches[self.cursor])
                self.cursor+=1
                self.elapsed+=time.monotonic()-tic
                if self.cursor%100==0 or self.cursor==1:
                    print('epoch',self.epoch,'batch',self.cursor,'updates',self.steps,'loss',round(self.total['loss']/self.total['clips'],4),
                          'skips',self.skipped,'grad',round(norm,3),'s',round(self.elapsed,1),flush=True)
                if self.cursor%250==0:self.save()
            check(self.total['clips']==len(self.train) and self.steps>0,'train coverage')
            self.save()
            if time.monotonic()-start>=seconds:
                print('SAFE_PAUSE before validation')
                return
            metrics=self.validate()
            train=result(self.total)
            train['loss']/=train['clips']
            row=dict(epoch=self.epoch,train_online=train,validation=metrics,updates=self.steps,skips=self.skipped,train_s=self.elapsed)
            self.hist.append(row)
            print('EPOCH',row,flush=True)
            if metrics['wer']<self.best:
                self.best=metrics['wer']
                save_pt(self.out/'best.pt',dict(binding=self.binding,weights=self.net.state_dict(),epoch=self.epoch,wer=self.best))
            self.epoch+=1
            self.total=Counter()
            self.cursor=0
            self.elapsed=0.
            self.order=None
            self.save()
            if time.monotonic()-start>=seconds:return
    @torch.no_grad()
    def evaluate(self):
        best=load_pt(self.out/'best.pt')
        check(best['binding']==self.binding and best['wer']==self.best,'wrong best')
        self.net.load_state_dict(best['weights'],strict=True)
        self.evaluated=True
        self.net.eval()
        if self.amp:torch.cuda.reset_peak_memory_stats()
        # Warm-up without consuming any validation reference.
        for _ in range(3):Stream(self.net).push(load_raw(self.train[0],self.shards)[:30],True)
        groups={'all':Counter(),'oov':Counter(),'in_vocab':Counter()}
        first,tail,elapsed,frames=[],[],0.,0
        name=self.out/'predictions_validation.jsonl'
        with name.with_suffix('.part').open('w',encoding='utf8') as f:
            for i,r in enumerate(self.val):
                guard()
                x=load_raw(r,self.shards)
                stream=Stream(self.net)
                decoder=GlossStream(self.vocab)
                hyp=[]
                finish,tt=0.,None
                for j in range(0,len(x),15):
                    end=min(len(x),j+15)
                    t=time.perf_counter()
                    new=stream.push(x[j:end],final=end==len(x))
                    complete=decoder.push(new,final=end==len(x))
                    hyp.extend(complete)
                    dt=time.perf_counter()-t
                    elapsed+=dt
                    finish=max(finish,end/30)+dt
                    if any(g!=INVALID for g in complete) and tt is None:tt=finish
                if tt is not None:first.append(tt)
                tail.append(finish-len(x)/30)
                frames+=len(x)
                check(hyp==decode(stream.tokens,self.vocab),'stream decoding')
                ref=r['tokens']
                group='oov' if any(t not in self.glosses for t in ref) else 'in_vocab'
                score(groups['all'],ref,hyp)
                score(groups[group],ref,hyp)
                print(json.dumps(dict(key=r['key'],ref=ref,hyp=hyp,first_s=tt,final_delay_s=tail[-1]),ensure_ascii=False),file=f)
                if (i+1)%250==0:print('EVAL',i+1,'/',len(self.val),flush=True)
        name.with_suffix('.part').replace(name)
        allc=groups['all']
        check(allc['N']==self.stats['validation_tokens'] and allc['clips']==len(self.val),'missing clips')
        report=dict(best_epoch=best['epoch'],completed_epochs=len(self.hist),parallel_validation_wer=self.best,
                    stream={k:result(c) for k,c in groups.items() if c},rtf=elapsed/(frames/30),seconds=elapsed,
                    clips_with_complete_gloss=len(first),first_complete_gloss_s_p50_p95=np.percentile(first,[50,95]).tolist() if first else None,
                    end_ms_p50_p95=(np.percentile(tail,[50,95])*1000).tolist(),frames=frames,
                    inference='FP32 batch1 on keypoints, 15-frame chunks, known endpoint',device=torch.cuda.get_device_name() if self.amp else 'cpu',
                    test_used=False)
        dump(self.out/'stream_validation.json',report)
        print('M4_V21_VALIDATION',report,flush=True)
        return report
