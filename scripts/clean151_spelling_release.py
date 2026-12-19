"""Verified spelling overlay on CLEAN151 development text, no change to source or model."""
from pathlib import Path
import csv,json,hashlib,re,tempfile,shutil,zipfile,gc
from collections import Counter
from scripts.gloss_clean151_oov_audit import (ROOT,DEV,OUT,PIN,SPELL,VARIANT,norm,inputs,guard,lines,sha,dump,
                                               check,write_csv,csv_sources,annotation_rows)
from scripts.gloss_direct_b import write_line,required
from scripts.gloss_loader import prepare_suffix
from scripts.clean151_motion_review import SHARDS,DEST

FINAL=ROOT/'07_spelling_reviewed'
ZIP='CLEAN151_SPELLING_DEV_INDEX_PRIVATE.zip'
SID={'buổi hop':'11160','cuổi kì':'10230','gia đinh':'1689','rât hay':'9381','sự kiện trì':'11205',
     'thiều nhi':'10665','ô nhiểm':'11507','phúng phíng':'10783','trêu trọc':'9618','lễ phât':'9640','kí':'2365'}
RULES=SPELL|VARIANT


def confirmed(rows):
    # Bind to reviewed occurrences only. Do not resolve any new homonym by guessing.
    check(set(SID)==set(RULES),'reviewed terms')
    needed={r['key']:r for r in rows if any(t in RULES for t in r['tokens'])}
    valid={}
    for path in csv_sources():
        for row in annotation_rows(path,{'Sentence_video_path','ID_sentence','Sentence','Sign_sentence'}):
            key='train/'+row['Sentence_video_path']
            if key not in needed:continue
            r=needed.pop(key)
            check(r['sid']==row['ID_sentence'],'reference mismatch')
            for g in set(r['tokens']).intersection(RULES):
                correct=RULES[g]
                check(SID[g]==r['sid'] and re.search(r'(?<!\w)'+re.escape(correct)+r'(?!\w)',norm(row['Sentence'])),
                      'missing spelling evidence')
                valid[key,g]=row['Sentence']
    check(not needed and {g for k,g in valid}==set(SID),'all reviewed')
    return valid


def build(stage):
    train,val,vocab,old=inputs()
    check(not set(vocab).intersection(RULES),'requires refitting train')
    check(sha(DEV/'DIRECT_MANIFEST.json')==PIN,'source')
    before=json.loads((DEV/'DIRECT_MANIFEST.json').read_bytes())
    del train,val
    gc.collect()
    guard()
    rows=list(lines(DEV/'validation.jsonl'))
    refs=confirmed(rows)
    dev=stage/'development'
    dev.mkdir()
    for name in ['train.jsonl','units.json']:
        shutil.copyfile(DEV/name,dev/name)
        check(sha(dev/name)==before['files'][name],'train immutable')
    edits=[]
    missing=Counter()
    new_clips=0
    with (dev/'validation.jsonl').open('w',encoding='utf-8') as out:
        for r in rows:
            seq=r['tokens'][:]
            for i,g in enumerate(seq):
                if g not in RULES:continue
                target=RULES[g]
                reference=refs[r['key'],g]
                edits.append([r['sid'],r['key'],i+1,g,target,'i/y' if g in VARIANT else 'chính tả',vocab[target],reference])
                r['tokens'][i]=target
            check(len(r['tokens'])==len(seq) and required(r['tokens'])<=r['frames'],'boundaries')
            unseen=[g for g in r['tokens'] if g not in vocab]
            missing.update(unseen)
            new_clips+=bool(unseen)
            write_line(out,r)
    check(len(edits)==23 and len({e[1] for e in edits})==23,'patch count')
    del rows
    guard()
    write_csv(stage/'edits.csv',['Mã câu','Clip','Vị trí gloss','Gốc','Đã sửa','Loại','Tần suất train','Câu tiếng Việt'],edits)
    write_csv(stage/'remaining_oov.csv',['Gloss','Lượt validation'],missing.most_common())
    write_csv(stage/'approved.csv',['Mã câu','Nhãn cũ','Nhãn mới','Lượt sửa','Đã có trong train'],
              ((SID[g],g,t,old[g],int(t in vocab)) for g,t in RULES.items()))
    manifest=dict(before,revision='CLEAN151_SPELLING_01',parent_development=PIN,patch=sha(stage/'edits.csv'),
                  files={f:sha(dev/f) for f in before['files']})
    dump(dev/'DIRECT_MANIFEST.json',manifest)
    dg=sha(dev/'DIRECT_MANIFEST.json')
    print('Verifying development shards',flush=True)
    *parts,stats=prepare_suffix(dev,dg,SHARDS,verify_shards=True)
    del parts
    check((stats['oov'],stats['oov_clips'],len(missing))==(missing.total(),new_clips,714)==(1572,1087,714),'recount')
    expect={**manifest['files'],'DIRECT_MANIFEST.json':dg}
    with zipfile.ZipFile(stage/ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for name in expect:z.write(dev/name,name)
    with zipfile.ZipFile(stage/ZIP) as z:
        check(z.testzip() is None and {f:hashlib.sha256(z.read(f)).hexdigest() for f in z.namelist()}==expect,'archive')
    dump(stage/'READY.json',dict(development=dg,parent=PIN,archive=sha(stage/ZIP),array_directory=str(SHARDS),
         patch=sha(stage/'edits.csv'),code=sha(__file__),stats=stats,oov_types=len(missing),
         oov_percent=100*missing.total()/stats['validation_tokens'],changed_clips=len(edits),edited_train=0,
         words_split=0,numeric_merges=0,training=False,test_used=False,exploratory_validation=True))
    print(stats)


if __name__=='__main__':
    check(not FINAL.exists(),'preserve prior review')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage=Path(tmp)/'release'
        stage.mkdir()
        build(stage)
        stage.rename(FINAL)
