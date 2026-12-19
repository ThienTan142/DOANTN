"""Filter entire sentence IDs before allocation. No assignment or vocabulary from a prior release."""
import csv,gc,json,tempfile
from collections import Counter,defaultdict
from pathlib import Path
from scripts.direct25_package import ROOT
from scripts.gloss_suffix_source import SRC,BASE as ORIGINAL,verify_source,now
from scripts.gloss_resplit import (DSU,allocate,SEED,grouping_keys,HARD,required,lines,guard,check,
                                   EVIDENCE,evidence,dump,sha,identity,write_line,write_csv)
from scripts.gloss_join_audit import MARK,SAFE_NUMBER

CLEAN=ROOT/'01_filtered'
PART=ROOT/'02_split'
MARKS=ORIGINAL/'05_join_audit/internal_marks.csv'
DIGEST='756cb398f6a6d8359c6a36d8d443c66eb2256f0a160a03c4d9b85daece11e9a3'


def reject_list():
    check(sha(MARKS)==DIGEST,'review list changed')
    with MARKS.open(encoding='utf-8-sig',newline='') as f:
        rejected={r['Gloss nguyên dạng sau chuẩn hóa'] for r in csv.DictReader(f) if r['Loại sơ bộ']=='Rà ngữ cảnh'}
    check(len(rejected)==151 and all(MARK.search(SAFE_NUMBER.sub('',g)) for g in rejected),'wrong scope')
    return rejected


def filter_source():
    guard()
    lock=verify_source()
    bad=reject_list()
    hits=defaultdict(set)
    for r in lines(SRC/'source.jsonl'):
        reasons=bad.intersection(r['tokens'] or ())
        if reasons:hits[r['sid']].update(reasons)
    check(set.union(*hits.values())==bad,'list coverage')
    ROOT.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        d=Path(tmp)/'filter'
        d.mkdir()
        dropped,kept,missing=Counter(),Counter(),Counter()
        excluded=[]
        with (d/'source.jsonl').open('w',encoding='utf8') as out,(d/'filtered.csv').open('w',encoding='utf-8-sig',newline='') as ff:
            w=csv.writer(ff)
            w.writerow(['CSV','Dòng','Góc','Mã câu','Gloss chuẩn hóa'])
            for i,r in enumerate(lines(SRC/'source.jsonl')):
                if i%1500==0:guard()
                sid,v=r['sid'],r['view']
                tokens=r['tokens']
                if sid in hits:
                    dropped[v]+=1
                    excluded.append([r['src'],r['line'],v,sid,' | '.join(sorted(hits[sid])),r['raw'],r['path']])
                elif not tokens:
                    missing[v]+=1
                else:
                    check('split' not in r and not bad.intersection(tokens),'contamination')
                    kept[v]+=1
                    write_line(out,r)
                    t=' | '.join(tokens)
                    w.writerow([r['src'],r['line'],v,sid,"'"+t if t.startswith(('=','+','-','@')) else t])
        write_csv(d/'removed.csv',['CSV','Dòng','Góc','Mã câu','Gloss bị gắn cờ','Nhãn gốc','Đường dẫn'],excluded)
        check(dropped+kept+missing==lock['views'],'source totals')
        data=dict(normalized=lock['digest'],list_digest=DIGEST,sids=len(hits),removed=dropped,incomplete=missing,
                  kept=kept,assigned=False,vocab_fitted=False,finished=now(),filtered=sha(d/'source.jsonl'),
                  removed_hash=sha(d/'removed.csv'),code=sha(__file__))
        dump(d/'LOCK.json',data)
        d.rename(CLEAN)
        print(data,flush=True)


def allocate_clean():
    guard()
    src=json.loads((CLEAN/'LOCK.json').read_bytes())
    check(src['filtered']==sha(CLEAN/'source.jsonl') and src['code']==sha(__file__),'clean source')
    conflict=evidence()
    meta={k:(h,n,s) for k,_,_,_,n,h,_,s in lines(EVIDENCE/'meta.jsonl')}
    problems=defaultdict(set)
    labels={}
    for r in lines(CLEAN/'source.jsonl'):
        if r['view']!='front':continue
        k='train/'+r['path']
        h,n,s=meta[k]
        t=tuple(r['tokens'])
        check(s==r['sid'],'ID')
        problems[s].update(HARD.intersection(r['flags']))
        if labels.setdefault(s,t)!=t:problems[s].add('inconsistent_id')
        if required(t)>n:problems[s].add('ctc_length')
    del labels
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        d=Path(tmp)/'split'
        d.mkdir()
        ds=DSU(len(meta))
        seen={}
        keys=[]
        excluded=Counter()
        with (d/'eligible.jsonl').open('w',encoding='utf8') as out,(d/'quarantine.jsonl').open('w',encoding='utf8') as q:
            for r in lines(CLEAN/'source.jsonl'):
                if r['view']!='front':continue
                k='train/'+r['path']
                h,n,s=meta.pop(k)
                if problems[s] or k in conflict:
                    excluded['conflict' if k in conflict else 'annotation']+=1
                    write_line(q,dict(key=k,sid=s,reasons=sorted(problems[s])+(['conflict'] if k in conflict else [])))
                    continue
                r.update(key=k,sha=h,frames=n)
                i=len(keys)
                for sig in grouping_keys(r):
                    ds.union(i,seen.setdefault(sig,i))
                keys.append(k)
                write_line(out,r)
        check(len(meta)==src['removed']['front'],'removed keypoint reconciliation')
        del seen,meta,problems
        gc.collect()
        guard()
        groups=defaultdict(list)
        for i,k in enumerate(keys):groups[ds.find(i)].append(k)
        roles,targets=allocate({identity(sorted(x)):x for x in groups.values()})
        totals=Counter(roles[v[0]][0] for v in groups.values())
        del groups,ds,keys
        gc.collect()
        counts=Counter()
        seen={}
        with (d/'assigned.jsonl').open('w',encoding='utf8') as out:
            for r in lines(d/'eligible.jsonl'):
                part,tag=roles[r['key']]
                for sig in grouping_keys(r):
                    check(seen.setdefault(sig,part)==part,'leak')
                counts[part]+=1
                r.update(component=tag,split=part)
                write_line(out,r)
        check(counts.total()+excluded.total()==src['kept']['front'],'balance')
        lock=dict(source_lock=sha(CLEAN/'LOCK.json'),seed=SEED,counts=counts,targets=targets,groups=totals,
                  overlap=0,quarantine=excluded,assigned=sha(d/'assigned.jsonl'),finished=now(),vocab_fitted=False,
                  allocator=sha('scripts/gloss_resplit.py'),code=sha(__file__))
        dump(d/'LOCK.json',lock)
        d.rename(PART)
        print(lock)


def verify():
    src=json.loads((CLEAN/'LOCK.json').read_bytes())
    lock=json.loads((PART/'LOCK.json').read_bytes())
    check(sha(__file__)==src['code']==lock['code'] and sha(CLEAN/'LOCK.json')==lock['source_lock'],'lock')
    check(src['normalized']==verify_source()['digest'] and src['filtered']==sha(CLEAN/'source.jsonl'),'source')
    check(lock['assigned']==sha(PART/'assigned.jsonl') and lock['allocator']==sha('scripts/gloss_resplit.py'),'split')
    return lock


if __name__=='__main__':
    if not CLEAN.exists():filter_source()
    if not PART.exists():allocate_clean()
    verify()
