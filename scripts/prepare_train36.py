"""Prepare 6 previous + 30 extra train-only NPZ demos. No predictions used during selection."""
import sys, json, csv, shutil, zipfile, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.build_train_lookup import build_index,check,file_hash,normalized,tokenize_gloss,require_memory_floor
OLD=ROOT.parent/'DOANTN_DEMO_TRAIN_6_CAU_20261212'
DEST=ROOT.parent/'DOANTN_DEMO_TRAIN_36_CAU'
STORAGE=Path('storage/processed/shards')
TOPICS={
'Giao tiếp':['Chào mọi người.','Chào buổi tối.','Cảm ơn vì tất cả.','Xin lỗi vì làm phiền.','Hẹn gặp lại sau.'],
'Ăn uống':['Bạn muốn uống gì?','Bạn thích trái cây gì?','Em thích ăn gà rán.','Tôi muốn ăn súp trứng.','Bạn có thích nấu ăn không?'],
'Học tập và công việc':['Bạn học lớp mấy?','Tôi thích môn Hóa.','Tôi phải đi làm.','Bạn làm việc bao lâu?','Tôi về nhà ăn trưa.'],
'Đi lại và mua sắm':['Bạn muốn đến đâu?','Tôi đi xe máy.','Em đi đường nào?','Bạn muốn cỡ nào?','Bạn muốn bao nhiêu?'],
'Thời gian và thời tiết':['Hôm nay là thứ ba.','Bạn về mấy giờ?','Văn phòng đóng cửa mấy giờ?','Có vẻ trời sẽ nắng.','Trời bắt đầu mưa rồi.'],
'Đời sống':['Tôi muốn đi xem phim.','Bạn pha cho tôi một tách trà nhé?','Tôi cảm thấy mệt một chút.','Bạn giữ gìn sức khỏe nhé.','Chúng ta ngồi xuống nghe nhạc một chút.']}
def main():
    require_memory_floor(640)
    pairs,_=build_index()
    import numpy as np
    from src.data.compact import materialize_features
    originals={tuple(k):v[0] for k,s,v in pairs if s=='unique'}
    topics={t:g for g,lines in TOPICS.items() for t in lines}
    old=json.loads((OLD/'MANIFEST.json').read_text('utf8'))['records']
    data={}
    with (ROOT/'data/splits/train.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            text=normalized(row['Sentence'])
            if text not in topics:continue
            tokens=tokenize_gloss(row['Sign_sentence'])
            if originals.get(tuple(tokens))==text:data['train/'+row['Sentence_video_path']]=(text,tokens)
    candidates={}
    for p in sorted(STORAGE.glob('shard_*-train.float32.manifest.json')):
        require_memory_floor()
        manifest=json.loads(p.read_text('utf8'))
        for sample in manifest['samples']:
            # Shard labels do not guarantee all records are train. Check split before any other field.
            if sample['split']!='train': continue
            key=sample['key']
            if key not in data or not 1<=sample['frames']<=400:continue
            text,tokens=data[key]
            check(sample['glosses']==tokens,'Gloss mismatch')
            if text not in candidates or key<candidates[text][0]:
                candidates[text]=(key,sample,p,manifest['sample_sha256'][key])
    check(set(candidates)==set(topics),str(set(topics)-set(candidates)))
    dest=DEST/'MAU_DAU_VAO'
    dest.mkdir(exist_ok=True,parents=True)
    check(not (DEST/'MANIFEST.json').exists(),'Already packaged')
    rows=[]
    def add(tokens,text,source,fps,frames,topic,source_file=None,features=None):
        require_memory_floor()
        check(originals.get(tuple(tokens))==text,'Unverified original')
        rid=f'D{len(rows)+1:02d}'
        f=dest/(rid+'_train.npz')
        if source_file:shutil.copyfile(source_file,f)
        else:np.savez_compressed(f,features=features,split=np.array('train'),fps=np.array(fps,dtype=np.float64))
        with np.load(f,allow_pickle=False) as z:
            check(set(z.files)=={'features','split','fps'} and z['split'].item()=='train','Metadata')
            x=z['features']
            check(x.shape==(frames,137,7) and np.isfinite(x).all() and (features is None or np.array_equal(x,features)),'Bad features')
        rows.append(dict(id=rid,topic=topic,input_file='MAU_DAU_VAO/'+f.name,split='train',reference_sentence=text,reference_glosses=tokens,source_key=source,frames=frames,fps=fps,npz_sha256=file_hash(f)))
    for r in old:
        f=OLD/r['input_file']
        check(r['split']=='train' and file_hash(f)==r['npz_sha256'],'Legacy train pack mismatch')
        add(r['reference_glosses'],r['reference_sentence'],r['source_key'],r['fps'],r['frames'],'Bộ 6 câu ban đầu',source_file=f)
    for text,topic in topics.items():
        key,s,p,digest=candidates[text]
        shard=np.load(p.with_name(p.name.replace('.manifest.json','.npy')),mmap_mode='r',allow_pickle=False)
        start=s['frame_offset']
        compact=np.asarray(shard[start:start+s['frames']])
        check(hashlib.sha256(compact.tobytes(order='C')).hexdigest()==digest,'Source slice corruption')
        add(s['glosses'],text,key[6:],s['fps'],s['frames'],topic,features=materialize_features(compact))
        del compact,shard
    check(len(set(r['npz_sha256'] for r in rows))==len(rows)==36,'Duplicate inputs')
    (DEST/'MANIFEST.json').write_text(json.dumps(dict(samples=36,split='train',selected_before_inference=True,test_used=False,records=rows),ensure_ascii=False,indent=2),'utf8')
    with (DEST/'DANH_SACH_CAU.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','topic','input_file','reference_sentence','reference_glosses','frames'])
        for r in rows:w.writerow([r['id'],r['topic'],r['input_file'],r['reference_sentence'],' | '.join(r['reference_glosses']),r['frames']])
    print('Prepared',len(rows),sum(r['frames'] for r in rows),'frames')
if __name__=='__main__':main()
