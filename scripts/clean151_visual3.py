"""Read-only skeleton plots and synchronized player for three compound hypotheses."""
from scripts.clean151_nine_review import D,ROOT,OUTPUT,load_raw,SHARDS,check,guard,lines,write_csv,sha,SEG,dump
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from collections import Counter
import csv, json, numpy as np,base64,hashlib
from functools import lru_cache

TARGET=['nói chuyện với','màu gì','bạn nói']
DEST=ROOT/'09_visual3'
MAN='e72e18d2e4064b128e41c5392cea5e9503bfeac71e2ba4f47d7c8afb28c44736'
EDGES=[(0,1),(0,5),(0,17),(5,9),(9,13),(13,17)]+[(s+i,s+i+1) for s in [1,5,9,13,17] for i in range(3)]
BODY=[(43,44),(43,45),(45,47),(44,46),(46,48)]
COL=['#0ee5ba','#ffac56']


def records():
    guard()
    check(sha(D/'DIRECT_MANIFEST.json')==MAN,'wrong development version')
    m=json.loads((D/'DIRECT_MANIFEST.json').read_bytes())
    check(not m['test_included'],'unexpected split')
    with (OUTPUT/'contexts.csv').open(encoding='utf-8-sig') as f:
        chosen={r[-1]:r for r in list(csv.reader(f))[1:] if r[0] in TARGET and r[-2] in ('Mẫu validation','Đối chiếu')}
    result=[]
    for role in ('validation','train'):
        p=D/(role+'.jsonl')
        check(sha(p)==m['files'][p.name],'input')
        for r in lines(p):
            if r['key'] not in chosen:continue
            g,s,sid,_,text,_,_=chosen.pop(r['key'])
            check((s,sid)==(role,r['sid']) and r['file'].startswith(role+'_') and r['fps']==30,'identity')
            w=r['tokens']
            part=[g] if role=='validation' else list(SEG[g])
            idx=[i for i in range(len(w)) if w[i:i+len(part)]==part]
            check(len(idx)==1,'ambiguous')
            r.update(g=g,idx=idx[0],width=len(part),text=text,group=r['key'].split('/')[1][-1],id=len(result))
            result.append(r)
    check(not chosen and len(result)==69 and sum(r['frames'] for r in result)==13633,'filter')
    return result


def points(r):
    guard()
    raw=load_raw(r,SHARDS)
    ok=raw[:,43:45,3].min(1)>0
    valid=raw[:,:,3]>0
    check(ok.any() and np.isfinite(raw).all(),'reference geometry')
    shoulders=raw[ok,43:45,:2]
    center=np.median(shoulders.mean(1),axis=0)
    width=np.median(np.linalg.norm(shoulders[:,0]-shoulders[:,1],axis=1))
    check(width>0.01,'width')
    xy=(raw[:,:,:2]-center)/width
    xy[~valid]=np.nan
    return xy


@lru_cache(None)
def font(size,b=False):
    return ImageFont.truetype('C:/Windows/Fonts/segoeui'+('b' if b else '')+'.ttf',size)


def panel(rows,items,filename,caption,cols=11,size=132):
    guard()
    sw=2
    W=cols*size
    H=82+len(items)*(size+59)
    im=Image.new('RGB',(W*sw,H*sw),'#0b1626')
    draw=ImageDraw.Draw(im)
    def label(x,y,t,sz=15,b=False,c='#ebf1f7'):
        draw.text((x*sw,y*sw),t,font=font(sz*sw,b),fill=c)
    label(14,8,caption,23,True)
    label(14,44,'Số khung tính từ 0   /   30 hình mỗi giây   /   Hai màu theo hai luồng tay   /   Đoạn xem xét, chưa xác nhận ranh giới',15,False,'#adc0d4')
    for j,(id,lo,hi) in enumerate(items):
        r=rows[id]
        xy=points(r)
        y=76+j*(size+59)
        role='VAL' if r['split']=='validation' else 'TRAIN'
        label(12,y,f"{role}   ·   câu {r['sid']}   ·   G{r['group']}    #{id:02d}",16,True,'#64e1e8' if role=='VAL' else '#a6beff')
        label(295,y,'  |  '.join(r['tokens'])[:125],16)
        for jx,t in enumerate(np.linspace(lo,hi,len(range(cols))).round().astype(int)):
            left=jx*size
            top=y+29
            draw.rectangle((sw*(left+2),sw*top,sw*(left+size-2),sw*(top+size-1)),fill='#12253a')
            pts=xy[t]
            def pix(i):
                x1,y1=pts[i]
                return (int(sw*(left+size*(.50+.36*x1))),int(sw*(top+size*(.484+.32*y1))))
            def visible(i):
                return np.isfinite(pts[i]).all() and abs(pts[i,0])<1.34 and abs(pts[i,1])<1.47
            for i in (42,*range(55,137)):
                if visible(i):
                    x1,y1=pix(i)
                    draw.ellipse((x1-1,y1-1,x1+1,y1+1),fill='#a7bed0')
            for off,edges,color,th in [(0,BODY,'#8facc8',4),(0,EDGES,COL[0],3),(21,EDGES,COL[1],3)]:
                for a,b in edges:
                    if visible(a+off) and visible(b+off):
                        draw.line([pix(a+off),pix(b+off)],fill=color,width=th)
            for i in [0,4,8,12,16,20,21,25,29,33,37,41]:
                if visible(i):
                    x1,y1=pix(i)
                    draw.ellipse((x1-3,y1-3,x1+3,y1+3),fill=COL[int(i>=21)])
            label(left+size//2-12,top+size,str(t),13,False,'#9fbed8')
    im.resize((W,H),Image.Resampling.LANCZOS).save(filename)
