"""Compare nine OOV compounds with context-filtered consecutive train glosses. No dataset edits."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,json,re,tempfile
import numpy as np
from scripts.clean151_motion_review import (ROOT,SHARDS,guard,load_raw,descriptors,distances,span,
                                            N,check,lines,write_csv,sha,dump)
from scripts.clean151_spelling_release import FINAL
from scripts.gloss_resplit import csv_sources,annotation_rows
from scripts.gloss_clean151_oov_audit import norm

D=FINAL/'development'
OUTPUT=ROOT/'08_nine_review'
EXPECTED={'bạn nói':124,'giờ mấy':54,'tôi gọi':32,'nói chuyện với':19,'mới mua':18,
          'nhiều bạn':12,'màu gì':12,'hẹn gặp':12,'xong chưa':11}
SEG={g:tuple(g.rsplit(' ',1)) for g in EXPECTED}
SHIFTS=(0,-.15,.15)


def reason(g,r,raw,text,i):
    # Context filters only, never label corrections.
    sid=r['sid']
    if re.search(r'[.?!…]\s*$',raw.split('|')[i]):return 'Qua dấu kết câu trong gloss gốc'
    if g=='nhiều bạn' and sid=='6655':return 'Qua dấu kết câu trong tiếng Việt'
    if g=='nhiều bạn' and sid=='11174':return 'Nhiều chỉ mức uống, bạn là người sở hữu'
    if g=='giờ mấy' and sid=='9':return 'Hỏi tổng số giờ trong ngày'
    if g=='tôi gọi' and sid=='6134':return 'Gọi món'
    if g=='mới mua' and sid not in ('9204','11955'):return 'Chưa rõ mới chỉ vật mới hay thời điểm mua'
    if g=='xong chưa' and sid=='2853':return 'Câu kể chưa xong'
    if g=='bạn nói' and 'bạn nói đúng' not in norm(text):return 'Không có cùng cụm bạn nói đúng'
    return ''


def collect(rows):
    pos=defaultdict(list)

    v=defaultdict(list)
    selected={}
    for k,r in enumerate(rows):
        ts=r['tokens']
        for i,t in enumerate(ts):
            if t in SEG:
                check(r['split']=='validation','unexpected training compound')
                v[t].append((k,i,i+1))
                selected[r['key']]=k
            if r['split']=='train' and i+1<len(ts):
                pair=(t,ts[i+1])
                g=' '.join(pair)
                if SEG.get(g)==pair:
                    pos[g].append((k,i,i+2))
                    selected[r['key']]=k
    check({g:len(p) for g,p in pos.items()}==EXPECTED,'train changed')
    check(sum(map(len,v.values()))==21,'val changed')
    refs={}
    for p in csv_sources():
        for row in annotation_rows(p,{'Sentence_video_path','ID_sentence','Sentence','Sign_sentence'}):
            key='train/'+row['Sentence_video_path']
            if key not in selected:continue
            k=selected.pop(key)
            check(rows[k]['sid']==row['ID_sentence'],'ID mismatch')
            refs[k]=(row['Sign_sentence'],row['Sentence'])
    check(not selected,'missing text')
    return pos,v,refs


def run(dest):
    guard()
    check(sha(D/'DIRECT_MANIFEST.json')=='e72e18d2e4064b128e41c5392cea5e9503bfeac71e2ba4f47d7c8afb28c44736','release')
    m=json.loads((D/'DIRECT_MANIFEST.json').read_bytes())
    check(not m['test_included'] and set(m['files'])=={'train.jsonl','validation.jsonl','units.json'},'development')
    for f,h in m['files'].items():check(sha(D/f)==h,'index')
    rows=[r for s in ('train','validation') for r in lines(D/(s+'.jsonl'))]
    pos,v,refs=collect(rows)
    context=[]
    matched=defaultdict(list)
    pool=defaultdict(list)
    for k,r in enumerate(rows):
        if r['split']=='train':pool[len(r['tokens']),r['key'].split('/')[1]].append(k)
    sid=lambda k:rows[k]['sid']
    controls={}
    for g in EXPECTED:
        avoid={sid(k) for k,i,j in pos[g]+v[g]}
        for k,i,j in pos[g]+v[g]:
            raw,text=refs[k]
            why=reason(g,rows[k],raw,text,i) if j-i==2 else 'Mẫu validation'
            context.append([g,rows[k]['split'],sid(k),raw,text,why or 'Đối chiếu',rows[k]['key']])
            if why:continue
            matched[g].append((k,i,j))
            a=rows[k]
            opts=sorted(pool[len(a['tokens']),a['key'].split('/')[1]],key=lambda z:abs(rows[z]['frames']-a['frames']))
            keep={}
            for z in opts:
                if sid(z) in avoid or set(g.split())&set(' '.join(rows[z]['tokens'][i:j]).split()):continue
                keep.setdefault(sid(z),(z,i,j))
                if len(keep)>=5:break
            controls[k,i,j]=list(keep.values())
    write_csv(dest/'contexts.csv',['Gloss','Tập','Mã câu','Nhãn gốc','Tiếng Việt','Chọn đối chứng ngữ cảnh','Clip'],context)
    requested=defaultdict(set)
    for group in (v,matched,controls):
        for occs in group.values():
            for x in occs:requested[x[0]].add(x)
    data={}
    for n,k in enumerate(sorted(requested,key=lambda k:(rows[k]['file'],rows[k]['offset']))):
        if n%50==0:guard()
        r=rows[k]
        check(r['split'] in ('train','validation') and r['file'].startswith(r['split']+'_'),'development only')
        raw=load_raw(r,SHARDS)
        check(np.isfinite(raw).all(),'finite')
        points=descriptors(raw)
        for occ in requested[k]:
            parts=[]
            for mode in (0,1):
                lo,hi=span(r['tokens'],*occ[1:],mode,len(raw))
                for shift in SHIFTS:
                    slide=np.clip(round(shift*(hi-lo)),-lo,len(raw)-hi)
                    parts.append(points[np.linspace(lo+slide,hi+slide-1,N).round().astype(int)])
            data[occ]=np.stack(parts)
    results=[]
    individual=[]
    for g in EXPECTED:
        guard()
        comparisons=[(x,y) for x in v[g] for b in matched[g] for y in [b]+controls[b]]
        cost={}
        for j in range(0,len(comparisons),16):
            batch=comparisons[j:j+16]
            a,b=[np.concatenate([data[t[k]] for t in batch]) for k in (0,1)]
            cost.update(zip(batch,distances(a,b).reshape(-1,6)))
        clip_scores=[]
        for x in v[g]:
            margins=defaultdict(list)
            for y in matched[g]:
                if len(controls[y])<3:continue
                negatives=np.stack([cost[x,c] for c in controls[y]])
                positive=cost[x,y]
                if not np.isfinite(positive).all():continue
                valid=negatives[np.isfinite(negatives).all(axis=1)]
                if len(valid)<3:continue
                margins[sid(y[0])].append(np.median(valid,axis=0)-positive)
            score=np.median([np.median(a,axis=0) for a in margins.values()],axis=0) if margins else None
            if score is not None:clip_scores.append(score)
            individual.append([g,sid(x[0]),rows[x[0]]['key'],len(margins),*(np.round(score,5) if margins else ['']*6)])
        med=np.median(clip_scores,axis=0) if clip_scores else np.full(6,np.nan)
        results.append([g,' | '.join(SEG[g]),len(pos[g]),len({sid(x[0]) for x in pos[g]}),len(matched[g]),
                        len({sid(x[0]) for x in matched[g]}),len(v[g]),len(clip_scores),
                        int((med>0).sum()),int(np.all(np.array(clip_scores)>0,axis=1).sum()) if clip_scores else 0,
                        *np.round(med,5)])
    fields=['G0','G-15','G+15','T0','T-15','T+15']
    write_csv(dest/'compare.csv',['Gloss','Cách tách','Lượt train','Mã câu train','Lượt chọn','Mã câu chọn','Lượt val','Đủ dữ liệu','Số cửa sổ dương','Số clip dương cả 6',*fields],results)
    write_csv(dest/'clips.csv',['Gloss','Mã câu','Clip','Mã câu tham chiếu đủ dữ liệu',*fields],individual)
    vocab={g for r in rows if r['split']=='train' for g in r['tokens']}
    metrics=[]
    for alt in (False,True):
        miss=Counter()
        affected=total=0
        for r in rows:
            if r['split']!='validation':continue
            seq=tuple(y for g in r['tokens'] for y in (SEG.get(g,(g,)) if alt else (g,)))
            unseen=[t for t in seq if t not in vocab]
            miss.update(unseen)
            affected+=bool(unseen)
            total+=len(seq)
        metrics.append([total,len(miss),miss.total(),affected,100*miss.total()/total])
    check(metrics[0][:4]==[14004,714,1572,1087] and metrics[1][:3]==[14025,705,1551],'scenario')
    dump(dest/'stats.json',dict(code=sha(__file__),manifest=sha(D/'DIRECT_MANIFEST.json'),clips_loaded=len(requested),
         controls=Counter(len(z) for z in controls.values()),validation_original=metrics[0],simulation_only=metrics[1],
         training=False,labels_edited=False,test_used=False))
    print(results,metrics,len(requested))


if __name__=='__main__':
    check(not OUTPUT.exists(),'preserve prior files')
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        dest=Path(temp)/'audit'
        dest.mkdir()
        run(dest)
        dest.rename(OUTPUT)
