"""Build, verify and install local UI only. The private training index stays outside Sites source."""
from build_train_lookup import ROOT, STAGE, BASE, LOCAL, REPORT, stage, check, file_hash, require_memory_floor, read
from verify_train_lookup import verify
import os, sys, subprocess, shutil, json
def install():
    stage()
    verify(STAGE)
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/check_train_ui.py')],check=True)
    require_memory_floor()
    check((BASE/'model-manifest.json').is_file(),'Provide verified local model assets first')
    models=read(BASE/'model-manifest.json')['models']
    check([(m['alias'],m['selectedEpoch']) for m in models]==[('M1',48),('M2',50),('M3',42)],'Wrong models')
    for m in models:
        for a in [m['asset'],*m['externalFiles']]:
            rel=a['url'].lstrip('/')
            check(file_hash(BASE/rel)==a['sha256'],'Unexpected base weights')
            if (LOCAL/rel).exists():check(file_hash(LOCAL/rel)==a['sha256'],'Will not replace existing model')
    for src in BASE.rglob('*'):
        if not src.is_file():continue
        rel=src.relative_to(BASE)
        if (STAGE/rel).is_file():continue
        dest=LOCAL/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copyfile(src,dest)
        check(file_hash(dest)==file_hash(src),'Unexpected local asset: '+str(rel))
    updates=['static/train-index.mjs','static/lookup.mjs','guide.html','static/app.js','index.html']
    for name in ['sentence.mjs','core.mjs','speech.mjs','site-api.mjs','site-runtime.mjs','data.mjs']:
        rel='static/'+name
        if not (LOCAL/rel).exists():shutil.copyfile(STAGE/rel,LOCAL/rel)
        check(file_hash(LOCAL/rel)==file_hash(STAGE/rel),'Dependency mismatch')
    backups=STAGE.parent/'before_ambiguity_policy'
    for rel in updates:
        dest=LOCAL/rel
        if dest.exists() and not (backups/rel).exists():
            (backups/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(dest,backups/rel)
        temp=dest.with_suffix(dest.suffix+'.deploy')
        shutil.copyfile(STAGE/rel,temp)
        os.replace(temp,dest)
    verify(LOCAL)
    subprocess.run(['node',str(BASE.parent/'tools/check_static.mjs')],cwd=LOCAL.parent,check=True)
    print('LOCAL_TRAIN_LOOKUP_READY')
if __name__=='__main__':install()
