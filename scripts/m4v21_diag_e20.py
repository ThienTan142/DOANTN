# M4-V2.1 | Paste in ONE new Kaggle cell after STOP_AT_20. Validation only.
# No training, no changes to the live trainer, no external packages, no test input.
import csv, hashlib, json, math, statistics, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path

_DMODES=('greedy','beam8','greedy_blank_minus1')

def _dcheck(ok,msg):
    if not ok:
        raise RuntimeError('E20_DIAG_STOP: '+msg)

def _dbeam(frames,width=8):
    # Probability-domain prefix CTC. Common per-frame scaling leaves ranks unchanged.
    # frames = (blank, [(positive label, mass), ...]); repeat after blank is a new unit.
    beam={(): (1.,0.)}
    for blank, choices in frames:
        pool={}
        for prefix,(pb,pn) in beam.items():
            total=pb+pn
            dst=pool.setdefault(prefix,[0.,0.])
            dst[0]+=total*blank
            tail=prefix[-1] if prefix else 0
            for token,mass in choices:
                if token==tail:
                    dst[1]+=pn*mass
                    ext=pb*mass
                else:
                    ext=total*mass
                if ext:
                    pool.setdefault(prefix+(token,),[0.,0.])[1]+=ext
        top=sorted(pool,key=lambda p:sum(pool[p]),reverse=True)[:width]
        scale=sum(pool[top[0]])
        _dcheck(scale>0 and math.isfinite(scale),'beam mass')
        beam={p:(pool[p][0]/scale,pool[p][1]/scale) for p in top if sum(pool[p])>0}
    return list(next(iter(beam)))

def _dalign(ref,hyp):
    # Same (errors,S,D,I) ordering as engine.edits. Position is not a frame label.
    prev=[(j,0,0,j) for j in range(len(hyp)+1)]
    path=[]
    for i,x in enumerate(ref,1):
        row=[(i,0,i,0)]
        ops=['D']
        for j,y in enumerate(hyp,1):
            a,b,c=prev[j-1],prev[j],row[-1]
            if x==y:
                row.append(a);ops.append('=')
            else:
                opts=((a[0]+1,a[1]+1,a[2],a[3]),(b[0]+1,b[1],b[2]+1,b[3]),(c[0]+1,c[1],c[2],c[3]+1))
                k=min(range(3),key=opts.__getitem__)
                row.append(opts[k]);ops.append('SDI'[k])
        prev=row
        path.append(ops)
    i,j=len(ref),len(hyp)
    out=[]
    while i or j:
        op=path[i-1][j] if i else 'I'
        if op!='I':
            i-=1;out.append((i,op))
        if op!='D':j-=1
    return prev[-1],out[::-1]

def _dspell(gloss,pieces):
    # Structural coverability, not a new target or a claim that the model learned it.
    s='▁'+gloss.replace(' ','␠')
    reachable={0}
    for i in range(len(s)):
        if i in reachable:
            reachable.update(j for j in range(i+1,len(s)+1) if s[i:j] in pieces)
    return len(s) in reachable

def _dfragment(ids,vocab):
    groups=[]
    for token in ids:
        p=vocab[token-1]
        if not groups or p.startswith('▁'):groups.append('')
        groups[-1]+=p
    reasons=Counter(missing_start=0,empty_piece_group=0,invalid_space=0)
    for s in groups:
        s=s.replace('␠',' ')
        if not s.startswith('▁'):reasons['missing_start']+=1
        elif not s[1:]:reasons['empty_piece_group']+=1
        elif s[1:]!=' '.join(s[1:].split()):reasons['invalid_space']+=1
    return dict(reasons)

def _ddecode(r,paths,vocab,known,decode,invalid,edits):
    result={}
    for mode,tokens in paths.items():
        hyp=decode(tokens,vocab)
        ref=r['tokens']
        (err,s,d,i),ops=_dalign(ref,hyp)
        bad=_dfragment(tokens,vocab)
        _dcheck((err,s,d,i)==edits(ref,hyp) and sum(bad.values())==hyp.count(invalid),'edit/BPE parity')
        result[mode]=dict(hyp=hyp,pieces=[vocab[k-1] for k in tokens],D_indices=[n for n,o in ops if o=='D'],
            errors=err,S=s,D=d,I=i,correct=int(not err),empty=int(not hyp),predicted=len(hyp),
            invalid_fragments=hyp.count(invalid),invalid_clips=int(invalid in hyp),**bad,
            novel=sum(x not in known and x!=invalid for x in hyp),
            novel_correct=sum(o=='=' and ref[n] not in known for n,o in ops))
    return result

def _dsummarize(rows,mode):
    c=Counter()
    for row in rows:
        c.update({k:v for k,v in row[mode].items() if isinstance(v,int)})
    n=sum(len(r['ref']) for r in rows)
    t=sum(r['frames'] for r in rows)
    return dict(decoder=mode,clips=len(rows),N=n,**c,wer=c['errors']/n,deletion_rate=c['D']/n,
        insertion_rate=c['I']/n,exact=c['correct']/len(rows),empty_rate=c['empty']/len(rows),
        length_ratio=c['predicted']/n,frames=t,source_blank_argmax=sum(r['blank_frames'] for r in rows)/t,
        source_blank_probability=sum(r['blank_sum'] for r in rows)/t,
        source_p_blank_ge_099=sum(r['high_blank'] for r in rows)/t,
        shortlist_mass=sum(r['retained'] for r in rows)/t)

def _dpaired(rows):
    import numpy as np
    # Resample connected components together, recomputing corpus WER in each draw.
    grouped=defaultdict(lambda: [0,0,0])
    for r in rows:
        g=grouped[r['component']]
        g[0]+=len(r['ref'])
        for i,m in enumerate(_DMODES[1:],1):g[i]+=r[m]['errors']-r['greedy']['errors']
    a=np.array(list(grouped.values()),dtype=np.int64)
    rng=np.random.default_rng(42)
    draws=[]
    for _ in range(40):
        s=a[rng.integers(0,len(a),size=(50,len(a)))].sum(axis=1)
        draws.append(100*s[:,1:]/s[:,0:1])
    lo,hi=np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
    return {m:dict(delta_wer_pp=float(100*a[:,j+1].sum()/a[:,0].sum()),ci95_pp=[float(lo[j]),float(hi[j])],
                   components=len(a),resamples=2000,seed=42,
                   better_clips=sum(r[m]['errors']<r['greedy']['errors'] for r in rows),
                   worse_clips=sum(r[m]['errors']>r['greedy']['errors'] for r in rows))
            for j,m in enumerate(_DMODES[1:])}

def _ddecision(history,parity):
    # Descriptive training trend, separate from changes caused by the decoder.
    w=[x['validation']['wer'] for x in history]
    gain=100*(min(w[:15])-min(w[15:20]))
    median_gain=100*(statistics.median(w[10:15])-statistics.median(w[15:20]))
    if not parity:decision='CHECK_GREEDY_REPLAY'
    elif gain>0 and median_gain>0:decision='CONTINUE_21_25_REVIEW'
    else:decision='REVIEW_BEFORE_21'
    return dict(recommendation=decision,best_gain_pp=gain,median_gain_pp=median_gain,
                train_online_loss_change=history[19]['train_online']['loss']-history[14]['train_online']['loss'])

def _dcsv(dest,items):
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader();w.writerows(items)

def _dreport(rows,freq,vocab,history,folder,meta):
    groups=defaultdict(list)
    gloss={}
    pieces=set(vocab)
    for row in rows:
        ref=row['ref'];n=len(ref)
        groups['all'].append(row)
        groups['any_oov' if any(x not in freq for x in ref) else 'in_vocab'].append(row)
        groups['len_1_3' if n<=3 else 'len_4_6' if n<=6 else 'len_7_plus'].append(row)
        groups['has_train_1_4' if any(0<freq[x]<5 for x in ref) else 'no_train_1_4'].append(row)
        for j,x in enumerate(ref):
            if x not in gloss:
                gloss[x]=dict(gloss=x,train_count=freq[x],spellable=_dspell(x,pieces),N=0,
                              **{m+'_D':0 for m in _DMODES})
            g=gloss[x];g['N']+=1
            for m in _DMODES:g[m+'_D']+=int(j in row[m]['D_indices'])
    stats={k:{m:_dsummarize(v,m) for m in _DMODES} for k,v in groups.items()}
    allm=stats['all'];base=allm['greedy']
    expected=min(history,key=lambda h:h['validation']['wer'])['validation']
    diff={k:[expected[k],base[k]] for k in ('clips','N','S','D','I','errors','correct','empty','invalid_fragments')
          if base[k]!=expected[k]}
    paired=_dpaired(rows)
    trend=_ddecision(history,not diff)
    unspellable=sum(g['N'] for g in gloss.values() if not g['spellable'])
    report=dict(**meta,all_metrics=allm,paired_vs_greedy=paired,trend=trend,greedy_mismatch=diff,
                unspellable_ref_tokens=unspellable,validation_only=True,test_used=False,optimizer_updates_in_diagnostic=0)
    _dcsv(folder/'groups.csv',[dict(group=g,**s) for g,modes in stats.items() for s in modes.values()])
    _dcsv(folder/'deletions.csv',sorted(gloss.values(),key=lambda g:(-g['greedy_D'],g['gloss'])))
    _dcsv(folder/'history.csv',[dict(epoch=h['epoch'],train_loss=h['train_online']['loss'],
          train_online_wer=h['train_online']['wer'],**h['validation']) for h in history])
    (folder/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    def pct(x):return f'{100*x:.2f}%'
    lines=['# Chẩn đoán M4-V2.1 sau 20 epoch','',
        f"Checkpoint tốt nhất ở epoch {meta['best_epoch']}. Validation gồm {base['clips']} clip, {base['N']} gloss.",
        'So sánh cùng logits FP32, chunk 15, bỏ padding. Beam gộp xác suất đường CTC theo tiền tố BPE, '
        'rộng 8, giữ blank và 12 token khác mỗi frame, không dùng mô hình ngôn ngữ. '
        'Nhánh blank −1 chỉ trừ 1 khỏi logit blank khi chọn argmax.','',
        '| Decoder | WER | S | D | I | D/N | Câu rỗng | Câu đúng | Độ dài dự đoán/chuẩn | Mảnh lỗi |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,v in allm.items():
        lines.append(f"| {m} | {pct(v['wer'])} | {v['S']} | {v['D']} | {v['I']} | {pct(v['deletion_rate'])} | {v['empty']} | {v['correct']} | {v['length_ratio']:.3f} | {v['invalid_fragments']} |")
    lines+=['','## Blank, lỗi bỏ sót và BPE','',
        f"Blank đứng đầu ở {pct(base['source_blank_argmax'])} frame. Xác suất blank trung bình {pct(base['source_blank_probability'])}. "
        f"Số frame có P(blank) ≥ 0,99 chiếm {pct(base['source_p_blank_ge_099'])}. Beam giữ trung bình {pct(base['shortlist_mass'])} khối xác suất mỗi frame.",
        'CTC cho phép nhiều frame blank. Cần xem đồng thời WER, D, S và I khi thay đổi decoder. '
        'Vị trí bỏ sót dựa trên một căn chỉnh edit tối ưu ở mức gloss, không phải thời điểm trong video.',
        f"Greedy có {base['missing_start']} nhóm thiếu dấu mở, {base['empty_piece_group']} nhóm rỗng và {base['invalid_space']} nhóm sai khoảng trắng. "
        f"Có {unspellable} lượt gloss tham chiếu không thể ghép chính xác từ từ điển BPE đầu ra. "
        'Gloss ngoài từ điển train vẫn được chấm nguyên văn.','']
    for g in ('in_vocab','any_oov','len_7_plus','has_train_1_4'):
        if g in stats:
            a=stats[g]
            lines.append(f"- {g} ({a['greedy']['clips']} clip) có WER Greedy {pct(a['greedy']['wer'])} và Beam {pct(a['beam8']['wer'])}.")
    lines+=['','| Tần suất gloss trong train | Lượt chuẩn | Tỷ lệ bỏ sót Greedy | Tỷ lệ bỏ sót Beam |',
            '|---|---:|---:|---:|']
    for name,lo,hi in [('OOV',0,0),('1–4',1,4),('5–19',5,19),('20+',20,math.inf)]:
        bucket=[g for g in gloss.values() if lo<=g['train_count']<=hi]
        count=sum(g['N'] for g in bucket)
        if count:
            rates=[pct(sum(g[m+'_D'] for g in bucket)/count) for m in _DMODES[:2]]
            lines.append(f'| {name} | {count} | {rates[0]} | {rates[1]} |')
    lines+=['','## Chênh lệch với Greedy','',
        'Đơn vị là điểm phần trăm WER. Khoảng 95% từ 2.000 lần bootstrap ghép cặp theo component. '
        'Các so sánh mang tính thăm dò trên validation đã dùng chọn checkpoint.']
    for m,p in paired.items():
        lo,hi=p['ci95_pp'];v=allm[m]
        note='giảm WER' if hi<0 else 'tăng WER' if lo>0 else 'chưa thấy khác biệt rõ'
        lines.append(f"- {m} {p['delta_wer_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}], {note}. "
                     f"ΔD {v['D']-base['D']:+d}, ΔS {v['S']-base['S']:+d}, ΔI {v['I']-base['I']:+d}.")
    notes={'CHECK_GREEDY_REPLAY':'Tạm dừng. Kết quả Greedy không khớp lịch sử. Kiểm tra summary.json trước khi kết luận.',
           'CONTINUE_21_25_REVIEW':'Có tiến triển ở cả hai phép so sánh. Có thể thử 21–25 rồi đánh giá lại trước khi dùng ngân sách còn lại.',
           'REVIEW_BEFORE_21':'Chưa có cải thiện đồng thời ở cả hai phép so sánh. Nên rà lỗi trước khi tiếp tục.'}
    lines+=['','## Có nên chạy tiếp đến 50?','',
        f"Mức giảm WER tốt nhất của 16–20 so với 1–15 là {trend['best_gain_pp']:+.2f} điểm. "
        f"Mức giảm trung vị của 16–20 so với 11–15 là {trend['median_gain_pp']:+.2f} điểm. "
        'Giá trị dương là cải thiện.',notes[trend['recommendation']],
        'Đây là quy tắc hỗ trợ quyết định. Kết quả ở một checkpoint không dự báo được WER epoch 50. '
        'Chưa đo độ trễ streaming hoặc đánh giá trên test. Script không tự chạy training.']
    (folder/'REPORT_VI.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return report

def _dinfer(net,runner,valid,vocab,freq,folder):
    import torch
    from m4v2.codec import decode,INVALID
    from m4v2.engine import edits
    from m4v2.model import emit
    from m4v2.data import guard
    rows=[]
    ordered=sorted(valid,key=lambda r:r['frames'])
    start=time.monotonic()
    with torch.inference_mode(), (folder/'predictions.jsonl').open('w',encoding='utf8') as f:
        for i in range(0,len(ordered),4):
            guard()
            batch=ordered[i:i+4]
            x,lens=runner.batch(batch)
            logits=net(x,lens,15)
            _dcheck(tuple(logits.shape)==(len(batch),max(r['frames'] for r in batch),len(vocab)+1)
                    and logits.dtype==torch.float32 and torch.isfinite(logits).all().item(),'invalid logits')
            pred=logits.argmax(-1)
            values,idx=logits[:,:,1:].max(-1)
            alt=torch.where(logits[:,:,0]-1>=values,0,idx+1)
            probs=logits.softmax(-1)
            top,ids=probs[:,:,1:].topk(min(12,len(vocab)),dim=-1)
            for b,r in enumerate(batch):
                n=r['frames']
                _dcheck(n==lens[b].item() and n>0,'invalid length')
                pb=probs[b,:n,0].double().tolist()
                weights=top[b,:n].tolist()
                labels=(ids[b,:n]+1).tolist()
                path=pred[b,:n].tolist()
                greedy=[];alt_ids=[]
                emit(path,0,greedy);emit(alt[b,:n].tolist(),0,alt_ids)
                beam=_dbeam(((p,list(zip(j,w))) for p,j,w in zip(pb,labels,weights)))
                row=dict(key=r['key'],component=r['component'],ref=list(r['tokens']),frames=n,
                         blank_frames=path.count(0),blank_sum=sum(pb),high_blank=sum(p>=.99 for p in pb),
                         retained=sum(pb)+sum(map(sum,weights)))
                row.update(_ddecode(r,dict(greedy=greedy,beam8=beam,greedy_blank_minus1=alt_ids),
                                    vocab,freq,decode,INVALID,edits))
                rows.append(row)
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            if len(rows)%200==0 or len(rows)==len(ordered):
                f.flush()
                print('DIAG_VALIDATION',len(rows),'/',len(ordered),'seconds',round(time.monotonic()-start,1),flush=True)
    return rows

def _dgate(cfg,stats,train,valid,vocab,runner,out,code_hash,history):
    _dcheck(out.name=='M4_V21_BPE2048' and runner.out==out and runner.cfg==cfg,'wrong runner')
    _dcheck(code_hash==cfg['code']=='9577d14dc48f4f2b8f696f0d01ed472dc015cfde4b65e7d1463874b11505315f'
            and stats['fingerprint']=='45b2a4b9928b0026956a334f0af2251e0d6a2bfe26ee92c2a5fff7d0788af578','wrong code/data')
    _dcheck(cfg['test_used'] is False and stats['test_used'] is False and cfg['blank']==0 and cfg['chunk_eval']==15,'contract')
    _dcheck((len(train),len(valid),len(vocab))==(21765,2721,2020) and runner.train is train and runner.val is valid
            and runner.vocab==vocab and runner.stats==stats,'development scope')
    _dcheck(all(r['split']=='validation' for r in valid) and all(r['split']=='train' for r in train),'unexpected split')
    _dcheck(len(set(r['key'] for r in valid))==2721 and sum(r['frames'] for r in valid)==542107
            and sum(len(r['tokens']) for r in valid)==14027 and len(set(r['component'] for r in valid))==1149,'coverage')
    _dcheck((runner.epoch,runner.cursor)==(21,0) and runner.hist==history and
            [r['epoch'] for r in history]==list(range(1,21)),'wait for STOP_AT_20 or restore E20')
    _dcheck(all(r['updates']+r['skips']==1361*r['epoch'] and r['validation']['clips']==2721
            and r['validation']['N']==14027 and math.isfinite(r['validation']['wer']) for r in history),'history')
    return min(history,key=lambda r:r['validation']['wer'])

def _ddiag_e20(runner,train,valid,vocab,cfg,stats,out,code_hash):
    import torch
    from m4v2.data import sha,identity,guard
    from m4v2.engine import load_pt
    from m4v2.model import M4
    guard()
    _dcheck(torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0) and runner.device=='cuda','use T4')
    history=json.loads((out/'history.json').read_bytes())
    chosen=_dgate(cfg,stats,train,valid,vocab,runner,out,code_hash,history)
    watched=[out/n for n in ('config.json','dataset.json','vocab.json','best.pt','latest.pt','history.json','latest.sha256','best.sha256')]
    watched.extend(p for p in (out.parent/'M4_V21_E20.zip',out.parent/'M4_V21_RECOVERY.zip') if p.is_file())
    before={p.name:sha(p) for p in watched}
    _dcheck([before[k] for k in ('config.json','dataset.json','vocab.json')]==[
        '2fdb8d0675aa6a010f7f7771e3c8c5005eaf6a5f2908d88064830b80ae2ee183',
        'df9fc20bc06f37eba3c18eebba1f8353c4e2c788053d85ef1ad4b4a7ade2eaa4',
        'e74e717ddc19fcbd88fad789932de7bd4e10bd5445e4f1e969d1277f31e0220a'],'frozen files')
    bind=identity([cfg,stats['fingerprint'],vocab])
    latest=load_pt(out/'latest.pt')
    _dcheck(latest['binding']==runner.binding==bind and latest['history']==history and (latest['epoch'],latest['cursor'])==(21,0)
            and latest['steps']==runner.steps==history[-1]['updates'] and latest['skipped']==runner.skipped==history[-1]['skips']
            and latest['best']==chosen['validation']['wer'],'latest E20')
    del latest
    best=load_pt(out/'best.pt')
    _dcheck(best['binding']==bind and best['epoch']==chosen['epoch'] and best['wer']==chosen['validation']['wer'],'best.pt')
    print('DIAG_BEST_VERIFIED',chosen['epoch'],'WER',best['wer'],'SHA256',before['best.pt'],flush=True)
    freq=Counter(g for r in train for g in r['tokens'])
    _dcheck(len(freq)==9592 and sum(x not in freq for r in valid for x in r['tokens'])==1810,'gloss coverage')
    version=time.strftime('%Y%m%d_%H%M%S',time.gmtime())
    folder=out.parent/('M4_V21_DIAG_E20_'+version)
    folder.mkdir(exist_ok=False)
    def runner_state():
        return (runner.epoch,runner.cursor,runner.steps,runner.skipped,
                getattr(getattr(runner,'net',None),'training',None),getattr(runner,'evaluated',False))
    state=runner_state()
    cpu_rng=torch.get_rng_state()
    gpu_rng=torch.cuda.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        # CPU construction only. Never apply best weights to the live model.
        net=M4(len(vocab)+1)
    net.load_state_dict(best['weights'],strict=True)
    del best
    net.to(runner.device).eval()
    rows=_dinfer(net,runner,valid,vocab,freq,folder)
    del net
    _dcheck(len(rows)==2721 and {r['key'] for r in rows}=={r['key'] for r in valid},'validation incomplete')
    _dcheck(state==runner_state()
            and torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state()),'live state changed')
    _dcheck(before=={p.name:sha(p) for p in watched},'checkpoint changed during diagnosis')
    meta=dict(best_epoch=chosen['epoch'],digests=before,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),
              chunk=15,beam_width=8,nonblank_topk=12,greedy_blank_shift=-1,decoder_unit='BPE',metric='corpus gloss WER')
    report=_dreport(rows,freq,vocab,history,folder,meta)
    dst=folder.with_suffix('.zip')
    tmp=dst.with_suffix('.part')
    with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.iterdir()):z.write(p,p.name)
    with zipfile.ZipFile(tmp) as z:
        _dcheck(z.testzip() is None and len(z.namelist())==6 and all(sha(folder/n)==hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()),'output ZIP')
    tmp.replace(dst)
    h=sha(dst)
    dst.with_suffix('.sha256').write_text(h)
    print((folder/'REPORT_VI.md').read_text(encoding='utf8'))
    print('DIAG_ARCHIVE_VERIFIED',dst,h,flush=True)
    print('DECISION',report['trend']['recommendation'],'NO_TRAINING / NO_TEST',flush=True)
    return report

if __name__=='__main__':
    _dcheck(READY and DATA_OK and PREFLIGHT_OK and MODE=='RESUME','finish setup first')
    M4_V21_E20_DIAG=_ddiag_e20(run,TRAIN,VAL,VOCAB,CFG,STATS,OUT,CODE_HASH)
