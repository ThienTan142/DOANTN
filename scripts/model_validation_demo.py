"""Export the same twelve validation fixtures as the offline notebook (no test data)."""
from pathlib import Path
import tempfile,zipfile,json,csv,shutil,numpy as np
from scripts.model_test import TARGET,PACK,PROJECT,PRED,development
from m4.data import guard,load_raw,sha,check
from app.live_server import parse_raw

def export():
    guard(768)
    development()
    dest=TARGET/'validation_demo';dest.mkdir(exist_ok=True)
    guide = PROJECT/'docs/MODEL_E22.md'
    if guide.is_file():
        shutil.copyfile(guide, TARGET/'HUONG_DAN.md')
    with tempfile.TemporaryDirectory() as td,zipfile.ZipFile(TARGET/PACK) as z:
        records=json.loads(z.read('probe.json'))
        preds=[json.loads(l) for i,l in enumerate(PRED.read_text('utf-8').splitlines()) if i%247==0]
        with (dest/'Doi_chieu.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['Tệp','Khung hình','Gloss tham chiếu','Dự đoán E22 trên T4','Khớp trọn câu'])
            for i,(r,row) in enumerate(zip(records,preds,strict=True)):
                (Path(td)/r['file']).write_bytes(z.read(r['file']))
                x=load_raw(r,Path(td));p=dest/f'validation_{i+1:02}.npz'
                np.savez_compressed(p,compact=x,split='validation',fps=30)
                a,fps=parse_raw(p.read_bytes(),p.name)
                check(fps==30 and np.array_equal(x,a) and row['hyp']==r['expected'],'demo mismatch')
                w.writerow([p.name,len(x),' | '.join(row['ref']),' | '.join(row['hyp']),int(row['ref']==row['hyp'])])
        print('12_FILES_PASS',sum(row['ref']==row['hyp'] for row in preds),'exact')
    out=TARGET.parent/'model_E22_demo_validation.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.iterdir()):
            if p.name=='Doi_chieu.csv' or p.name.startswith('validation_') and p.suffix=='.npz':
                z.write(p,p.name)
    with zipfile.ZipFile(out) as z:check(len(z.namelist())==13 and z.testzip() is None,'ZIP CRC')
    print('DEMO_ARCHIVE',sha(out))
if __name__=='__main__':export()
