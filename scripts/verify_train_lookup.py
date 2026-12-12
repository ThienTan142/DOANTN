"""Exercise the actual JavaScript lookup for every train row without copying references into source."""
import csv, json, subprocess, sys
from pathlib import Path
from build_train_lookup import ROOT,STAGE,REPORT,LOCAL,tokenize_gloss,normalized,require_memory_floor,check,file_hash
def verify(dist):
    require_memory_floor()
    train=ROOT/'data/splits/train.csv'
    check(file_hash(train)==json.loads((REPORT/'summary.json').read_text('utf8'))['train_sha256'],'Train source changed')
    with subprocess.Popen(['node',str(ROOT/'scripts/local_g2t/verify.mjs'),str(dist)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding='utf8') as proc:
        with train.open(encoding='utf-8-sig',newline='') as f:
            for i,row in enumerate(csv.DictReader(f)):
                if i%500==0:require_memory_floor()
                proc.stdin.write(json.dumps([tokenize_gloss(row['Sign_sentence']),normalized(row['Sentence'])],ensure_ascii=False)+'\n')
        proc.stdin.close()
        result=proc.stdout.read()
        check(proc.wait()==0,'Node QA failed')
    print(result.strip())
    (REPORT/('verified_local.json' if dist==LOCAL else 'verified_stage.json')).write_text(result,'utf8')
if __name__=='__main__': verify(LOCAL if '--local' in sys.argv else STAGE)
