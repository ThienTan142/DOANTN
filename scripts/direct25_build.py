"""Build two self-contained notebooks from the project's original ModelV1 sources."""
import ast, json, sys, hashlib, tempfile, importlib
from pathlib import Path
from m4.data import sha,guard,dump,identity,check,ram
from scripts.direct25_package import INDEX,SHARDS,OUT,FP,MANIFEST
ROOT=Path(__file__).resolve().parents[1]
def bundle():
    def src(n):return (ROOT/n).read_text(encoding='utf8')
    # Keep the original notebook source hashes, including trailing line breaks.
    base=src('m4/data.py')
    data=base[:base.index('MANIFEST=')]+base[base.index('def check('):base.index('def allow(')]+base[base.index('def load_raw('):].rstrip() + '\n\n'
    loader=src('scripts/gloss_loader.py').replace('from m4.data import','from .data import')
    engine=src('m4/engine.py').replace('M4_RECOVERY.zip','MODEL_V1_DIRECTGLOSS_RECOVERY.zip')
    engine=engine.replace("print('TRAIN M4',","print('TRAIN ModelV1-DirectGloss',")
    # Preserve the exact ordering, gradients, objective and scheduling of the single-device trainer.
    sources=dict(data=data,loader=loader,model=src('m4/model.py'),engine=engine,
                 checks=src('m4/checks.py').split("if __name__")[0],
                 integration=src('m4/integration.py').split('def test_roundtrip')[0],
                 runtime=src('scripts/direct25_runtime.py').rstrip() + '\n\n\n')
    for k,v in sources.items():ast.parse(v)
    check(sources['model']==src('m4/model.py'),'architecture changed in bundling')
    return sources

def local():
    guard(1500)
    code=bundle()
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        pkg=tmp/'dg25'
        pkg.mkdir()
        (pkg/'__init__.py').touch()
        for k,v in code.items():(pkg/(k+'.py')).write_text(v,encoding='utf8')
        sys.path.insert(0,td)
        import torch
        from dg25 import runtime as rt
        from dg25.checks import smoke
        from dg25.integration import fixture
        from dg25.engine import Run,load_pt
        torch.set_num_threads(1)
        print('TORCH_CPU',torch.__version__,ram(),flush=True)
        smoke(9366,'cpu')
        guard()
        (tmp/'synth').mkdir()
        fixture(tmp/'synth','cpu',single_step=True)
        guard()
        tr,va,vocab,stats=rt.prepare(INDEX,SHARDS)
        print('FULL_INDEX_QC',stats,ram(),flush=True)
        out=tmp/'one'/rt.NAME
        cfg=rt.config(identity(code))
        def init(o):
            o.mkdir(parents=True)
            for k,v in [('dataset',stats),('config',cfg),('vocab',vocab)]:dump(o/(k+'.json'),v)
            return Run(tr,va,vocab,stats,SHARDS,o,'cpu',cfg)
        real=init(out)
        rt.probe(real)
        check(real.steps==0 and real.cursor==0 and not real.opt.state,'unintended step')
        real.save()
        del real
        guard()
        dst=tmp/'two'/rt.NAME
        new=init(dst)
        rt.recover(out.parent,dst,'RESUME')
        new.resume()
        check(new.steps==0 and new.epoch==1 and not new.opt.state,'fresh restore')
        try:rt.recover(out.parent,dst,'START')
        except ValueError:pass
        else:raise AssertionError('START with prior weights')
        try:rt.recover(tmp/'empty',dst,'RESUME')
        except ValueError:pass
        else:raise AssertionError('RESUME without prior weights')
        dump(OUT/'cpu_check.json',dict(source=identity(code),torch=torch.__version__,model=sha(ROOT/'m4/model.py'),
             real_updates=0,synthetic_resume=True,classes=9366,parameters=rt.EXPECTED,
             dataset=stats['fingerprint'],all_clips_verified=True,real_ctc=True,streaming_synthetic=True,
             test_used=False))
        print('CPU_PASS',identity(code),ram(),flush=True)



def notebook(mode):
    check(mode in ('START','RESUME'),'run mode')
    cells=[]
    def add(s,kind='code'):
        s=s.strip()+'\n'
        obj=dict(cell_type=kind,metadata={},source=s.splitlines(True),id='dg25-'+str(len(cells)))
        if kind=='code':
            ast.parse(s)
            obj.update(outputs=[],execution_count=None)
        cells.append(obj)
    def md(s):add(s,'markdown')
    md(f"""# ModelV1-DirectGloss · {mode} · 25 epoch
**Giữ notebook và dữ liệu Private.** Chọn GPU Tesla T4, tắt Internet. Gắn đúng một dataset MODEL_V1_DIRECTGLOSS_DATA_PRIVATE.
{'Bắt đầu từ seed 42, không gắn checkpoint. Chỉ dùng một lần cho lượt chạy mới.' if mode=='START' else 'Gắn thêm đúng một Output Private của lần chạy DirectGloss gần nhất. Thiếu checkpoint hoặc sai cấu hình sẽ dừng.'}

Dùng 21.778 clip train và 2.722 clip validation. Mỗi gloss nguyên vẹn có một ID. Chấm lỗi cả gloss ngoài từ điển. Tối đa 25 epoch **tổng**. Chạy Save & Run All để lưu phiên bản có Output. Với Run All tương tác, cần lưu hoặc tải recovery trước khi tắt phiên.
Muốn chỉ kiểm tra thì đặt RUN_TRAINING = False ở ô đầu. Khi đã chạy xong ô kiểm tra, đổi RUN_TRAINING ở ô 5 để bắt đầu trong cùng phiên.""")
    md('## 1. Chọn chế độ và kiểm tra Tesla T4')
    add(f"""from pathlib import Path
import sys, os, time, json, hashlib, tempfile, shutil, importlib, gc, zipfile, contextlib
import torch, numpy as np, psutil
MODE={mode!r}
RUN_TRAINING=True
STOP_AFTER_EPOCH=25
BUDGET_HOURS=9
START_TIME=time.monotonic()
INPUT=Path('/kaggle/input')
WORK=Path('/kaggle/working')
TMP=Path('/kaggle/temp/dg25')
CODE_OK=DATA_OK=READY=FINISHED=False
if not INPUT.is_dir() or not WORK.is_dir() or not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):
    raise RuntimeError('Chọn GPU T4 trong Settings. Chưa huấn luyện.')
if psutil.virtual_memory().available<4*2**30 or shutil.disk_usage(WORK).free<2*2**30:
    raise RuntimeError('Không đủ RAM hoặc dung lượng Output')
if not (1<=STOP_AFTER_EPOCH<=25 and 0<BUDGET_HOURS<=10):
    raise ValueError('Giới hạn phiên không hợp lệ')
if any(WORK.glob('MODEL_V1_DIRECTGLOSS_RECOVERY*')) or (WORK/'ModelV1_DirectGloss'/'latest.pt').exists():
    raise RuntimeError('Đã có checkpoint trong phiên. Bảo toàn Output và dùng RESUME trong phiên mới.')
TMP.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
torch.cuda.set_device(0)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
print('T4_DEVICE_PASS',MODE,torch.cuda.get_device_name(0),torch.__version__,torch.version.cuda,'single GPU')""")
    md('## 2. Xác minh mã nguồn tích hợp và chạy thử trên dữ liệu giả\n\nKiểm tra streaming, CTC, FP16, gradient, cập nhật thử và khôi phục. Toàn bộ trọng số thử được hủy.')
    code=bundle()
    add("""CODE_OK=DATA_OK=READY=False
SRC={}
"""+'\n'.join(f'SRC[{key!r}]={value!r}' for key,value in code.items())+f"""
CODE_HASH={identity(code)!r}
if hashlib.sha256(json.dumps(SRC,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=CODE_HASH:
    raise RuntimeError('Source digest mismatch')
base=Path(tempfile.mkdtemp(dir=TMP))
pkg=base/'dg25'
pkg.mkdir()
(pkg/'__init__.py').touch()
for k,v in SRC.items():(pkg/(k+'.py')).write_bytes(v.encode('utf8'))
sys.path.insert(0,str(base))
for k in list(sys.modules):
    if k=='dg25' or k.startswith('dg25.'):del sys.modules[k]
importlib.invalidate_caches()
from dg25 import runtime as rt
from dg25.data import check,sha,dump,identity
from dg25.engine import Run,load_pt,pack
from dg25.checks import smoke
from dg25.integration import fixture
check(identity(SRC)==CODE_HASH and sha(pkg/'model.py')==hashlib.sha256(SRC['model'].encode()).hexdigest(),'code')
OUT=WORK/rt.NAME
ARCHIVE=WORK/rt.ARCHIVE
check(not any(p.suffix.lower() in ('.pt','.pth','.ckpt') or 'RECOVERY' in p.name.upper() for p in INPUT.rglob('*')) if MODE=='START' else True,'Remove recovery inputs before START')
smoke(9366,'cuda')
with tempfile.TemporaryDirectory(dir=TMP) as scratch:
    with (TMP/'fixture.log').open('w') as f, contextlib.redirect_stdout(f):
        fixture(scratch,'cpu',single_step=True)
gc.collect()
torch.cuda.empty_cache()
CODE_OK=True
print('SYNTHETIC_PASS',CODE_HASH)""")
    md('## 3. Kiểm tra bộ dữ liệu CLEAN151_SPELLING_01\n\nChỉ chấp nhận manifest đã khóa. Kiểm tra SHA-256, ranh giới clip, độ dài CTC, mã nhãn và tính độc lập giữa train và validation.')
    add("""DATA_OK=READY=False
check(CODE_OK,'Run cell 2')
ROOT=rt.stage(INPUT,TMP/'development')
SHARDS=ROOT/'shards'
TRAIN,VAL,VOCAB,STATS=rt.prepare(ROOT,SHARDS)
DATA_OK=True
print('DIRECT_DATA_PASS',STATS)""")
    md('## 4. Khởi tạo hoặc khôi phục và kiểm tra dữ liệu trên GPU\n\nGiữ nguyên kiến trúc ModelV1. Đầu ra 9.365 gloss và blank ID 0. Kiểm tra microbatch 4 với bốn clip train dài nhất trên bản thử riêng.')
    add(f"""READY=False
check(DATA_OK and MODE=={mode!r},'Run cell 3 and use the correct notebook')
check(not ARCHIVE.exists() and not (OUT/'latest.pt').exists() and not (OUT/'best.pt').exists(),'Preserve active run')
OUT.mkdir(exist_ok=True)
CFG=rt.config(CODE_HASH)
for name,obj in [('config',CFG),('dataset',STATS),('vocab',VOCAB)]:dump(OUT/(name+'.json'),obj)
rt.recover(INPUT,OUT,MODE)
run=Run(TRAIN,VAL,VOCAB,STATS,SHARDS,OUT,'cuda',CFG)
if MODE=='RESUME':
    run.resume()
    check(run.hist==json.loads((OUT/'history.json').read_bytes()),'checkpoint history')
else:
    check(run.epoch==1 and run.steps==run.cursor==0 and not run.hist and not run.opt.state,'scratch only')
rt.probe(run)
gc.collect()
torch.cuda.empty_cache()
READY=True
print('DIRECT_READY',MODE,'next epoch',run.epoch,'batch',run.cursor,'steps',run.steps,'cap',CFG['cap'])""")
    md('## 5. Huấn luyện và đánh giá sau mỗi epoch\n\nChỉ chạy sau DIRECT_READY. Mỗi 250 nhóm batch, trước và sau validation sẽ ghi checkpoint. Khi gặp SAFE_PAUSE, lưu Output rồi dùng RESUME.')
    add("""# Nếu chỉ vừa kiểm tra và muốn bắt đầu trong cùng phiên, bỏ dấu # ở dòng sau.
# RUN_TRAINING=True
check(READY and CODE_OK and DATA_OK and CFG==rt.config(CODE_HASH),'setup incomplete or configuration changed')
check(type(STOP_AFTER_EPOCH) is int and 1<=STOP_AFTER_EPOCH<=25,'epoch limit')
check(not FINISHED,'Run completed. Do not start a second trainer.')
if RUN_TRAINING:
    READY=False
    seconds=BUDGET_HOURS*3600-(time.monotonic()-START_TIME)
    if run.epoch<=STOP_AFTER_EPOCH:
        check(seconds>0,'No budget left for training')
        run.fit(STOP_AFTER_EPOCH-run.epoch+1,seconds)
    check((OUT/'latest.pt').is_file(),'no checkpoint')
    FINISHED=True
    READY=True
    print('COMPLETED_EPOCHS',len(run.hist),'of 25','next group',run.cursor,'skips',run.skipped)
else:
    print('PREFLIGHT_ONLY_PASS · Chưa huấn luyện dữ liệu thật')""")
    md('## 6. Đọc lại checkpoint, xác minh lịch sử và recovery\n\nGiữ Output Private. Đây là tệp của phiên hiện tại đến khi phiên bản đã lưu thành công hoặc bạn đã tải về.')
    add("""check(READY,'Setup or training failed')
if FINISHED:
    state=load_pt(OUT/'latest.pt')
    check(state['binding']==run.binding and state['steps']==run.steps and state['cursor']==run.cursor and
          state['history']==run.hist and state['epoch']==len(run.hist)+1<=26,'latest checkpoint')
    check([e['epoch'] for e in run.hist]==list(range(1,len(run.hist)+1)),'history gaps')
    for e in run.hist:
        v=e['validation']
        check(v['clips']==2722 and v['N']==14004 and v['errors']==v['S']+v['D']+v['I'],'metrics')
    if run.hist:
        best=load_pt(OUT/'best.pt')
        winner=min(run.hist,key=lambda e:e['validation']['wer'])
        check(best['binding']==run.binding and best['epoch']==winner['epoch'] and best['wer']==winner['validation']['wer'],'best')
        print('BEST',winner)
        del best
    del state
    pack(OUT)
    check(sha(ARCHIVE)==ARCHIVE.with_suffix('.sha256').read_text().strip(),'recovery checksum')
    print('RECOVERY_VERIFIED',ARCHIVE,'completed',len(run.hist),'test_used=False')""")
    md('## 7. Đánh giá streaming trên validation với checkpoint tốt nhất\n\nĐánh giá sau 25 epoch, tách nhóm có và không có gloss ngoài từ điển. Nếu thời gian sắp hết, dùng RESUME với Output đã lưu để chỉ chạy đánh giá.')
    add("""check(READY,'Missing stage')
if FINISHED and len(run.hist)==25:
    if BUDGET_HOURS*3600-(time.monotonic()-START_TIME)>900:
        result=run.evaluate()
        print('STREAM_VALIDATION_PASS',result['best_epoch'])
    else:
        print('RESUME with E25 output for streaming only')
elif FINISHED:
    print('Save this private output and continue with RESUME')
else:
    print('Setup only')""")
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),
            language_info={'name':'python'},kaggle=dict(isInternetEnabled=False,isGpuEnabled=True,language='python',sourceType='notebook')),cells=cells)

def build():
    code=bundle()
    check(json.loads((OUT/'cpu_check.json').read_bytes())['source']==identity(code),'test this source before delivery')
    for mode in ['START','RESUME']:
        nb=notebook(mode)
        p=OUT/('ModelV1_DirectGloss_25_'+mode+'_PRIVATE.ipynb')
        dump(p,nb)
        cells=[''.join(c['source']) for c in json.loads(p.read_bytes())['cells'] if c['cell_type']=='code']
        check(len(cells)==7 and ('MODE='+repr(mode)) in cells[0] and 'run.fit(' in cells[4],'cells')
        parts={}
        for cell in cells:compile(cell,'notebook','exec')
        for a in ast.parse(cells[1]).body:
            if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Subscript):
                parts[ast.literal_eval(a.targets[0].slice)]=ast.literal_eval(a.value)
        check(parts==code and identity(parts) in cells[1],'notebook source mismatch')
        print('NOTEBOOK_COMPILE_PASS',p,sha(p))
if __name__=='__main__':build()
