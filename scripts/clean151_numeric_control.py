"""Check numeric OOV clips against train only using same-unit distractors."""
from collections import defaultdict,Counter
import csv,json, re
import numpy as np
from scripts.clean151_motion_review import DEST,inputs,lines,DEV,samples,sample_windows,distances,check,sha,write_csv,dump,guard
from scripts.gloss_numbers_audit import read_num


def run():
    inputs()
    rows=[r for s in ('train','validation') for r in lines(DEV/(s+'.jsonl'))]
    tests=[]
    by_unit=defaultdict(list)
    values={w:n for n in range(1,61) for w in (str(n),read_num(n))}
    for k,r in enumerate(rows):
        if r['split']!='train':continue
        for i,t in enumerate(r['tokens']):
            # Compare both spellings of exact integer quantities, same entire unit.
            label,_,unit=t.rpartition(' ')
            if unit in ('giờ','tuần','tháng','năm') and label in values:
                by_unit[unit].append((values[label],(k,i,i+1)))
    for tag,g,h,a,b in samples(rows):
        if tag!='number_oov':continue
        unit=g.split()[-1]
        num=int(g.split()[0])
        for sample in a+b:
            if rows[sample[0]]['split']!='validation':continue
            token=rows[sample[0]]['tokens'][sample[1]]
            if any(rows[z[0]]['split']=='train' for z in (a if token==g else b)):continue
            for n,other in by_unit[unit]:
                tests.append((token,n==num,sample,other))
    data,coverage,count=sample_windows(rows,{o for _,_,u,v in tests for o in (u,v)})
    result=defaultdict(lambda:defaultdict(list))
    raw=[]
    for i in range(0,len(tests),96):
        guard()
        block=tests[i:i+96]
        x,y=[np.concatenate([data[r[j]] for r in block]) for j in (2,3)]
        for (g,positive,u,v),d in zip(block,distances(x,y).reshape(-1,2)):
            a,b=rows[u[0]],rows[v[0]]
            raw.append([g,b['tokens'][v[1]],int(positive),a['sid'],b['sid'],a['key'],b['key'],*[round(z,5) if np.isfinite(z) else '' for z in d]])
            if np.isfinite(d).all():result[g,positive][b['sid']].append(d)
    summary=[]
    for g in sorted(set(t[0] for t in tests)):
        line=[g]
        for same in (True,False):
            d=result[g,same]
            check(d,'no reference keypoints')
            line.extend([len(d),sum(map(len,d.values())),*np.median([np.median(v,axis=0) for v in d.values()],axis=0).round(5)])
        summary.append(line)
    check(len(summary)==5,'numeric OOV')
    write_csv(DEST/'numeric_control.csv',['OOV','same_sids','same_pairs','same_gloss_window','same_word_window',
              'other_sids','other_pairs','other_gloss_window','other_word_window'],summary)
    write_csv(DEST/'numeric_pairs.csv',['OOV','train','same_quantity','val_sid','train_sid','val_clip','train_clip','dtw_gloss','dtw_words'],raw)
    print(count,len(tests),summary)


if __name__=='__main__':run()
