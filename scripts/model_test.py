"""Build a locked Kaggle evaluation. Default mode never opens the held-out split."""
from pathlib import Path
import argparse,json,ast,tempfile,zipfile,shutil,hashlib
from m4.data import guard,sha,check,load_raw,identity,np
from m4.selected import verify,MODEL,FILES,DEV,VALID,TRAIN
from m4.model_eval import check_lock,signature,PARENT,SPLIT
from scripts.direct25_package import ROOT,INDEX,SHARDS,OUT
from scripts.direct25_build import bundle

TARGET=OUT/'model_E22'
PROJECT=Path(__file__).resolve().parents[1]
PACK='MODEL_E22_PRIVATE.zip'
FINAL='MODEL_TEST_PRIVATE.zip'
PRED=OUT/'Results_V1/DirectGloss/predictions_validation.jsonl'

def development():
    verify()
    old=ROOT/'04_release/development/DIRECT_MANIFEST.json'
    new=INDEX/'DIRECT_MANIFEST.json'
    check(sha(old)==PARENT and sha(new)==DEV,'release chain')
    a,b=(json.loads(x.read_bytes()) for x in (old,new))
    check(a['split']==b['split']==SPLIT and a['source_lock']==b['source_lock'] and a['shards']==b['shards']
          and all(a['files'][x]==b['files'][x] for x in ('units.json','train.jsonl')),'incompatible holdout')
    check(sha(INDEX/'validation.jsonl')==VALID and sha(INDEX/'train.jsonl')==TRAIN,'dev indices')
    check(sha(PRED)=='900ca4004b2d8a0d399153227eb0d6dc8480b0dd37d339db1591a39c16cafc6a','validation reference')

def probes(dest):
    pred={r['key']:r for r in map(json.loads,PRED.read_text('utf8').splitlines())}
    excludes=[set() for _ in range(5)]
    samples=[]
    for split in ('train','validation'):
        with (INDEX/(split+'.jsonl')).open(encoding='utf8') as f:
            for i,line in enumerate(f):
                if i%500==0:guard()
                r=json.loads(line)
                check(r['split']==split,'split mismatch')
                for s,h in zip(excludes,signature(r)):s.add(h)
                if split!='validation':continue
                row=pred.pop(r['key'])
                check(row['ref']==r['tokens'],'wrong validation')
                if i%247==0:
                    n=len(samples)
                    x=load_raw(r,SHARDS)
                    fname=f'probe_{n:02d}.npy'
                    np.save(dest/fname,x,allow_pickle=False)
                    samples.append(dict(file=fname,sha=r['sha'],frames=len(x),offset=0,expected=row['hyp']))
    check(not pred and len(samples)==12 and len(excludes[0])==24500,'incomplete development set')
    (dest/'probe.json').write_text(json.dumps(samples,ensure_ascii=False),encoding='utf8')
    (dest/'exclude.json').write_text(json.dumps([sorted(s) for s in excludes]),encoding='utf8')

def writezip(name,sources):
    path=TARGET/name
    tmp=path.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for n,p in sources.items():
            guard()
            z.write(p,n)
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None and set(z.namelist())==set(sources),'package CRC')
    tmp.replace(path)
    path.with_suffix('.zip.sha256').write_text(sha(path)+'  '+name+'\n')
    print(name,path.stat().st_size,sha(path))

STAGE=r'''
import sys, pathlib, json, tempfile, zipfile, hashlib, shutil
from pathlib import Path
def check(ok,msg):
    if not ok:raise ValueError(msg)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stage(base,tmp,archive,marker,manifest,expected):
    dirs=list(base.rglob(marker))
    packs=list(base.rglob(archive))
    check(len(dirs)+len(packs)==1,'Attach exactly one '+archive+' or its extracted directory')
    if dirs:
        src=dirs[0].parent
        check(digest(src/marker)==manifest,'manifest mismatch')
        names=expected(src/marker)
        for name,h in names.items():
            p=src/name
            check(p.resolve().is_relative_to(src.resolve()) and digest(p)==h,'bad file '+name)
        return src
    tmp.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(packs[0]) as z:
        check(z.getinfo(marker).file_size<=100000,'large manifest')
        p=tmp/marker
        p.write_bytes(z.read(marker))
        check(digest(p)==manifest,'manifest mismatch')
        names=expected(p)
        check(set(z.namelist())==set(names)|{marker} and len(z.namelist())==len(names)+1,'extra file')
        for name,h in names.items():
            p=tmp/name
            check(p.resolve().is_relative_to(tmp.resolve()) and z.getinfo(name).file_size<512*1024**2,'unsafe file')
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as f,p.open('xb') as out:shutil.copyfileobj(f,out,1<<20)
            check(digest(p)==h,'bad file '+name)
    return tmp
'''

def notebook(pin):
    code=bundle()
    check(identity(code)==json.loads((MODEL/'config.json').read_bytes())['code'],'training source changed')
    src={k:code[k] for k in ['model','data']}
    for k in ['selected','model_eval']:src[k]=(PROJECT/'m4'/(k+'.py')).read_text(encoding='utf8')
    cells=[]
    def cell(s,kind='code'):
        if kind=='code':ast.parse(s)
        row=dict(cell_type=kind,metadata={},id='model-e22-'+str(len(cells)),source=s.splitlines(True))
        if kind=='code':row.update(execution_count=None,outputs=[])
        cells.append(row)
    cell('# model · E22 · Kaggle Private\nT4, Internet off. Chỉ gắn MODEL_E22_PRIVATE.zip để chạy 12 mẫu validation. Ô cuối mặc định khóa. Không huấn luyện.','markdown')
    cell(STAGE+'\nSRC='+repr(src)+'\nPIN='+repr(pin)+'''
WORK=Path('/kaggle/working')
BASE=Path('/kaggle/input')
tmp=Path(tempfile.mkdtemp(prefix='model_e22_'))
pkg=tmp/'dg_e22_private'
pkg.mkdir()
(pkg/'__init__.py').touch()
for name,s in SRC.items():(pkg/(name+'.py')).write_text(s,encoding='utf8')
sys.path.insert(0,str(tmp))
from dg_e22_private import selected as sel, model_eval as ev
check(Path(sel.__file__).parent==pkg,'Restart kernel before repeating setup')
model_path=stage(BASE,tmp/'model','MODEL_E22_PRIVATE.zip','E22_MANIFEST.json',PIN,lambda p:json.loads(p.read_bytes()))
sel.verify(model_path)
print('MODEL_HASH_PASS E22, test locked')
''')
    cell('''import torch
REPLAY=None
check(torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0),'Select GPU T4')
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
net,vocab=sel.load_selected(model_path,'cuda:0')
REPLAY=ev.smoke(net,vocab,model_path)
print('model E22, no optimizer, no test')
''')
    cell('## Chấm chính thức sau khi được phép\nChỉ sau khi khóa quy trình và gắn riêng MODEL_TEST_PRIVATE.zip mới bật ô dưới. Báo cáo WER của gloss gốc trước khi tra câu hoặc đọc tiếng Việt.','markdown')
    cell('''RUN_OFFICIAL_TEST = False
if RUN_OFFICIAL_TEST is not True:
    print('TEST LOCKED')
else:
    check(REPLAY==sel.FILES['model.pt'] and not net.training,'Validation must pass')
    out=WORK/'model_E22_test'
    check(not out.exists(),'Output already exists')
    excluded=[set(s) for s in json.loads((model_path/'exclude.json').read_bytes())]
    held=stage(BASE,tmp/'holdout','MODEL_TEST_PRIVATE.zip','HOLDOUT_MANIFEST.json',ev.HOLD,ev.check_lock)
    results=ev.evaluate(net,vocab,held,out,authorized=True,passed=REPLAY,excluded=excluded)
    path=Path(shutil.make_archive(str(out),'zip',out))
    path.with_suffix('.zip.sha256').write_text(digest(path))
    print('EVALUATION_COMPLETE',results,digest(path))
''')
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))

def build():
    guard(768)
    development()
    TARGET.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TARGET) as t:
        p=Path(t)
        probes(p)
        files={k:MODEL/k for k in FILES}
        files.update({f.name:f for f in p.iterdir()})
        lock=p/'E22_MANIFEST.json'
        lock.write_text(json.dumps({n:sha(f) for n,f in files.items()},sort_keys=True))
        files[lock.name]=lock
        nb=notebook(sha(lock))
        writezip(PACK,files)
        (TARGET/'model_E22_TEST_LOCKED.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
    print('TEST_LOCKED')

def package_final(*,approved=False):
    check(approved is True,'Test packaging locked')
    guard(768)
    development()
    TARGET.mkdir(parents=True,exist_ok=True)
    lock=ROOT/'04_release/sealed/HOLDOUT_MANIFEST.json'
    files={'HOLDOUT_MANIFEST.json':lock}
    for name,h in check_lock(lock).items():
        guard()
        p=(lock.parent if name=='test.jsonl' else ROOT/'03_arrays/sealed')/name
        check(p.is_file() and not p.is_symlink() and sha(p)==h,'holdout damaged')
        files[name]=p
    writezip(FINAL,files)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--approved-test-package',action='store_true')
    if p.parse_args().approved_test_package:package_final(approved=True)
    else:build()
