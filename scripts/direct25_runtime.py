"""Notebook support for the frozen ModelV1-DirectGloss experiment."""
from collections import Counter, defaultdict
from pathlib import Path
import json, shutil, hashlib, zipfile, re, gc
from .data import guard, check, ram, dump, sha, np, load_raw
from .loader import prepare_suffix

NAME='ModelV1_DirectGloss'
ARCHIVE='MODEL_V1_DIRECTGLOSS_RECOVERY.zip'
DATA='MODEL_V1_DIRECTGLOSS_DATA_PRIVATE.zip'
MAN='e72e18d2e4064b128e41c5392cea5e9503bfeac71e2ba4f47d7c8afb28c44736'
FP='4cea618cbf998ba0ab0bb39ee07ae8c62201b2b136be38276a4aee3c08722cd7'
EXPECTED=7313174

def config(code):
    return dict(name=NAME,code=code,seed=42,cap=25,micro=4,effective=16,lr=.0003,
                chunk_train=[12,15,18],chunk_eval=15,left=120,precision='AMP_FP16_CTC_FP32',
                sampler='70_uniform_30_context',test_used=False,classes=9366,blank=0,
                target='direct_gloss',metric='corpus_gloss_wer',split_manifest=MAN)

def members(raw):
    check(hashlib.sha256(raw).hexdigest()==MAN,'wrong dataset release')
    m=json.loads(raw)
    check(m['revision']=='CLEAN151_SPELLING_01' and m['test_included'] is False and
          set(m['files'])=={'train.jsonl','validation.jsonl','units.json'} and
          len(m['shards'])==112 and all(re.fullmatch(r'(train|validation)_\d{4}\.npy',k) for k in m['shards']),'unexpected files')
    return {'DIRECT_MANIFEST.json':MAN,**m['files'],**{'shards/'+k:v for k,v in m['shards'].items()}}

def stage(inp,tmp):
    # Only read members explicitly listed in the pinned manifest.
    guard()
    manifests=list(inp.rglob('DIRECT_MANIFEST.json'))
    packs=list(inp.rglob(DATA))
    check(len(manifests)+len(packs)==1,'Attach only one DirectGloss data package')
    tmp.mkdir(parents=True,exist_ok=True)
    if manifests:
        archive=None
        base=manifests[0].parent
        mapping=members(manifests[0].read_bytes())
        check({p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file()}==set(mapping),'foreign input files')
        check(all((base/k).resolve().is_relative_to(base.resolve()) for k in mapping),'unsafe path')
    else:
        archive=zipfile.ZipFile(packs[0])
        check(archive.getinfo('DIRECT_MANIFEST.json').file_size<100000,'index too large')
        mapping=members(archive.read('DIRECT_MANIFEST.json'))
        check(len(archive.namelist())==len(mapping) and set(archive.namelist())==set(mapping),'archive file list')
        check(sum(i.file_size for i in archive.infolist())<11*2**30,'archive too large')
    try:
        need=sum((i.file_size for i in archive.infolist())) if archive else sum((base/k).stat().st_size for k in mapping)
        missing=sum((tmp/k).stat().st_size for k in mapping if (tmp/k).is_file())
        check(shutil.disk_usage(tmp).free>need-missing+2*2**30,'temp disk')
        for i,(name,digest) in enumerate(mapping.items(),1):
            guard()
            dst=tmp/name
            dst.parent.mkdir(exist_ok=True,parents=True)
            if not dst.is_file() or sha(dst)!=digest:
                part=dst.with_suffix('.part')
                h=hashlib.sha256()
                with (archive.open(name) if archive else (base/name).open('rb')) as s,part.open('wb') as f:
                    while b:=s.read(1<<20):
                        h.update(b)
                        f.write(b)
                check(h.hexdigest()==digest,'corrupt input '+name)
                part.replace(dst)
            if i%20==0:print('DATA_SHA256',i,'/',len(mapping),flush=True)
    finally:
        if archive:archive.close()
    return tmp

def prepare(index,shards):
    train,val,vocab,stats=prepare_suffix(index,MAN,shards,verify_shards=False)
    check(stats['fingerprint']==FP and not stats['test_used'],'dataset binding')
    byfile=defaultdict(list)
    for r in train+val:byfile[r['file']].append(r)
    for i,(name,rows) in enumerate(sorted(byfile.items()),1):
        guard()
        a=np.load(shards/name,allow_pickle=False,mmap_mode='r')
        pos=0
        for r in sorted(rows,key=lambda x:x['offset']):
            n=r['frames']
            check(pos==r['offset'] and n>0,'offset')
            x=a[pos:pos+n]
            check(x.shape==(n,137,4) and x.dtype==np.float32 and np.isfinite(x).all()
                  and hashlib.sha256(x).hexdigest()==r['sha'],'raw slice '+name)
            pos+=n
        check(pos==len(a),'extra frames')
        del x,a
        if i%25==0:print('CLIP_QC',i,len(byfile),flush=True)
    ids=set(vocab)
    check(len(byfile)==112 and len({t for r in val for t in r['tokens'] if t not in ids})==714,'OOV types or missing shards')
    return train,val,vocab,stats

def recover(inp,out,mode):
    """Restore only this experiment. Never unpickle anything without identity and checksum checks."""
    packs=list(inp.rglob(ARCHIVE))
    # Kaggle may extract recovery uploads directly into a dataset root.
    folders=[p.parent for p in inp.rglob('latest.pt') if (p.parent/'config.json').is_file()]
    check(mode in ('START','RESUME'),'mode')
    if mode=='START':
        check(not packs and not folders and not any(inp.rglob('*.pt')) and not any(inp.rglob('*RECOVERY*.zip')),'Remove checkpoints for START')
        return
    check(len(packs)<=1 and len(folders)<=1 and (packs or folders),'RESUME requires a single saved DirectGloss Output')
    if packs and folders:check(folders[0].parent==packs[0].parent and folders[0].name==NAME,'multiple recoveries')
    files=['dataset.json','config.json','vocab.json','history.json','latest.sha256','latest.pt']
    if packs:
        src=packs[0]
        check(sha(src)==src.with_suffix('.sha256').read_text().strip(),'archive SHA-256')
        with zipfile.ZipFile(src) as z:
            if 'best.pt' in z.namelist():files+=['best.pt','best.sha256']
            check(len(z.namelist())==len(files) and set(z.namelist())==set(files) and z.testzip() is None,'archive members')
            for k in files[:3]:check(z.read(k)==(out/k).read_bytes(),'wrong experiment '+k)
            for k in files[3:]:
                with z.open(k) as s,(out/k).open('wb') as f:shutil.copyfileobj(s,f)
    else:
        src=folders[0]
        if (src/'best.pt').exists():files+=['best.pt','best.sha256']
        for k in files[:3]:check((src/k).read_bytes()==(out/k).read_bytes(),'wrong experiment '+k)
        for k in files[3:]:shutil.copyfile(src/k,out/k)
    check(sha(out/'latest.pt')==(out/'latest.sha256').read_text().strip(),'latest SHA-256')
    if 'best.pt' in files:check(sha(out/'best.pt')==(out/'best.sha256').read_text().strip(),'best SHA-256')

def probe(run):
    import torch
    from .model import emit
    from .engine import edits
    guard()
    check(sum(p.numel() for p in run.net.parameters())==EXPECTED,'ModelV1 parameter count')
    check(run.net.head.in_features==256 and run.net.head.out_features==9366 and run.net.left==120,'model shape')
    check(edits(['a','oov'],['a'])==(1,0,1,0),'OOV deletion')
    rs=[max(run.train,key=lambda r:r['frames']),next(r for r in run.train if 'nói chuyện' in r['tokens'])]
    for r in rs:
        ids=r['target_ids']
        out=[]
        last=0
        for k in ids:last=emit([k,k,0],last,out)
        check([run.vocab[k-1] for k in out]==list(r['tokens']),'direct CTC token mapping')
    run.net.eval()
    with torch.no_grad():
        x,l=run.batch(rs)
        y=run.net(x,l,15)
        check(y.shape==(2,int(l.max()),9366) and torch.isfinite(y).all().item(),'real logits')
        loss=torch.nn.functional.ctc_loss(y.float().log_softmax(-1).transpose(0,1),
             torch.tensor([k for r in rs for k in r['target_ids']],device=run.device),l.cpu(),
             torch.tensor([len(r['tokens']) for r in rs]),zero_infinity=False)
        check(torch.isfinite(loss).item(),'real CTC')
        print('TRAIN_INPUT_PROBE_PASS',list(y.shape),'no optimizer step')
    if run.amp:
        # Test peak memory with a disposable model, without consuming the training RNG.
        from .model import M4
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            temp=M4(9366).to('cuda').train()
            batch=sorted(run.train,key=lambda r:-r['frames'])[:4]
            a,b=run.batch(batch)
            with torch.autocast('cuda',dtype=torch.float16):logits=temp(a,b,18)
            loss=torch.nn.functional.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),
                  torch.tensor([k for r in batch for k in r['target_ids']],device='cuda'),b.cpu(),
                  torch.tensor([len(r['tokens']) for r in batch]),zero_infinity=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(temp.parameters(),1.,error_if_nonfinite=True)
            check(torch.isfinite(loss).item(),'long batch CTC')
            print('T4_MICRO4_BACKWARD_PASS',list(logits.shape),'peak MiB',round(torch.cuda.max_memory_allocated()/2**20,1))
