"""Private, read-only audit. Invoke via python -m scripts.clean151_player."""
from scripts.clean151_visual3 import *

FOCUS={0:(68,116),6:(74,134),18:(79,131),22:(124,181),2:(48,85),4:(98,138),5:(74,122),13:(20,52),12:(84,115),32:(76,112),1:(18,54),3:(44,104),8:(17,57),29:(40,90),9:(46,92)}
PAIRS=[[0,22],[2,13],[3,29]]

def audit(rows):
    m=json.loads((D/'DIRECT_MANIFEST.json').read_bytes())
    check(sha(D/'units.json')==m['files']['units.json'],'units')
    voc=json.loads((D/'units.json').read_bytes())['gloss_to_id']
    freq=Counter()
    seen=set()
    train=set()
    count=Counter()
    for r in lines(D/'train.jsonl'):
        w=r['tokens']
        check(r['split']=='train' and r['target_ids']==[voc[t] for t in w],'ids')
        freq.update(w)
        seen.add(r['key'])
        train.add(tuple(w))
        for g in TARGET:
            count[g]+=sum((a,b)==SEG[g] for a,b in zip(w,w[1:]))
    check(set(voc)==set(freq) and len(set(voc.values()))==len(voc) and all(g not in voc for g in TARGET),'train')
    check([count[g] for g in TARGET]==[19,12,124],'count')
    val=[]
    for r in lines(D/'validation.jsonl'):
        check(r['split']=='validation' and r['key'] not in seen,'split')
        val.append(tuple(r['tokens']))
    check(sum(t in TARGET for row in val for t in row)==7,'coverage')
    out=[]
    for s in [[],*[ [g] for g in TARGET], TARGET]:
        miss=Counter()
        affected=total=new_match=0
        for w in val:
            alt=tuple(z for t in w for z in (SEG[t] if t in s else (t,)))
            new_match+=int(alt!=w and alt in train)
            oov=[t for t in alt if t not in voc]
            miss.update(oov)
            affected+=bool(oov)
            total+=len(alt)
        out.append([' + '.join(s) or 'Gốc',total,len(miss),sum(miss.values()),affected,round(sum(miss.values())*100/total,5),new_match])
    check(out[0][1:5]==[14004,714,1572,1087] and out[-1][1:4]==[14011,711,1565],'metrics')
    print(len(seen),len(val),len(voc),out)
    write_csv(DEST/'oov.csv',['Giả định tách','Số lượt gloss','Số loại OOV','Số lượt OOV','Clip có OOV','% OOV','Clip sửa trùng chuỗi train'],out)
    return dict(train=len(seen),validation=len(val),vocabulary=len(voc),occurrences=count,ids={t:voc[t] for g in TARGET for t in SEG[g]},scenarios=out)

def build():
    rows=records()
    stats=audit(rows)
    with (OUTPUT/'clips.csv').open(encoding='utf-8-sig') as f:
        scores={r[2]:sum(float(n)>0 for n in r[4:]) for r in list(csv.reader(f))[1:] if r[0] in TARGET}
    for g,(i,j) in zip(TARGET,PAIRS):
        check(rows[i]['g']==rows[j]['g']==g and rows[i]['split']=='validation' and rows[j]['split']=='train','pair')
    data=[]
    qc=[]
    for r in rows:
        xy=points(r)
        i=r['id']
        lo,hi=FOCUS.get(i,(0,len(xy)-1))
        check(0<=lo<=hi<len(xy),'bounds')
        hands=np.isfinite(xy[:,:42,0]).reshape(len(xy),2,21).sum(axis=2)
        h=hands[lo:hi+1]
        missing=int((h.sum(1)==0).sum())
        n1,n2=(h==21).sum(axis=0).tolist()
        both=int((h==21).all(axis=1).sum())
        diff=np.linalg.norm(xy[lo:hi+1,:21]-xy[lo:hi+1,21:42],axis=2).max(1)
        close=np.flatnonzero((h==21).all(1)&(diff<.05))+lo
        score=scores.get(r['key'],'')
        qc.append([i,r['g'],r['split'],r['sid'],len(xy),lo,hi,hi-lo+1,n1,n2,both,missing,score,' '.join(map(str,close)),r['key'],r['sha']])
        if i in FOCUS:print(i,lo,hi,hi-lo+1,n1,n2,both,missing,score)
        valid=np.isfinite(xy)
        check(np.abs(xy[valid]).max()<7.999,'quantization range')
        arr=np.where(valid,np.rint(xy*4096),-32768).astype('<i2')
        check(np.array_equal(arr==-32768,~valid) and np.abs(arr[valid]/4096.-xy[valid]).max()<=.000123,'roundtrip')
        entry={k:r[k] for k in ['id','g','idx','width','sid','group','split','text','tokens','frames']}
        entry.update(lo=lo,hi=hi,b64=base64.b64encode(arr.tobytes()).decode())
        data.append(entry)
    write_csv(DEST/'clip_qc.csv',['#','Cụm','Tập','Mã câu','Tổng khung','Từ','Đến','Số khung xem','Xanh đủ 21','Cam đủ 21','Cả hai đủ','Không có điểm tay','Cửa sổ DTW dương trên 6','Khung hai tay gần trùng XY dưới 5% bề rộng vai','Key','SHA256'],qc)
    guard()
    js=json.dumps(dict(rows=data,edges=EDGES,body=BODY,pairs=PAIRS),ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    page=Path(__file__).with_name('clean151_visual3.html').read_text(encoding='utf-8')
    check(page.count('__PAYLOAD__')==1,'template')
    (DEST/'DOI_CHIEU.html').write_text(page.replace('__PAYLOAD__',js),encoding='utf-8')
    stats.update(manifest=MAN,points_clips=len(rows),frames=sum(r['frames'] for r in rows),training=False,test_used=False,edits=[],player_sha256=sha(DEST/'DOI_CHIEU.html'))
    dump(DEST/'checks.json',stats)

if __name__=='__main__':
    build()
