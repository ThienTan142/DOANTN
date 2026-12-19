"""Estimate boundary ambiguity on frozen training and validation labels. No rules fitted or applied."""
from collections import Counter, defaultdict
from functools import lru_cache
from scripts.gloss_conflicts import HERE, group, allocation
from scripts.gloss_resplit import DEV, check, write_csv, lines, dump, json

def audit():
    allocation()
    freq=Counter()
    adjacent=Counter()
    whole=defaultdict(set)
    for r in lines(DEV/'train.jsonl'):
        ts=tuple(r['tokens'])
        freq.update(ts)
        whole[' '.join(ts)].add(ts)
        for i in range(len(ts)):
            for j in range(i+2,len(ts)+1):
                adjacent[ts[i:j]]+=1
    check(set(freq)==set(json.loads((DEV/'units.json').read_bytes())['gloss_to_id']),'vocab')
    variants=defaultdict(list)
    for ts,n in adjacent.items():
        variants[' '.join(ts)].append((n,ts))
    @lru_cache(None)
    def split(phrase):
        if phrase in freq:return (phrase,)
        w=phrase.split()
        choices=[]
        for i in range(1,len(w)):
            head=' '.join(w[:i])
            if head not in freq:continue
            tail=split(' '.join(w[i:]))
            if tail:choices.append((head,*tail))
        return min(choices,key=lambda t:(len(t),t),default=())
    counts=Counter()
    oov=Counter()
    stats=Counter()
    bytype=defaultdict(set)
    for r in lines(DEV/'validation.jsonl'):
        ts=tuple(r['tokens'])
        stats['clips']+=1
        stats['tokens']+=len(ts)
        stats['same_flat_train_sentence']+=int(' '.join(ts) in whole)
        for i,t in enumerate(ts):
            if t in freq:continue
            stats['oov']+=1
            oov[t]+=1
            known=max(variants.get(t,[]),default=(0,()))
            pieces=split(t)
            if known[0]:
                check(pieces,'split coverage')
                pieces=known[1]
            rev=set()
            for j in range(i+1):
                for k in range(i+1,len(ts)+1):
                    txt=' '.join(ts[j:k])
                    if k-j>1 and txt in freq:rev.add((ts[j:k],txt))
            for name,condition in [('split',pieces),('adjacent',known[0]),('join',rev),
                                   ('union',pieces or rev),('strict_union',known[0] or rev)]:
                if condition:
                    stats[name]+=1
                    bytype[name].add(t)
            counts[t,group(pieces),known[0],' // '.join(f'{group(x)} → {y}' for x,y in sorted(rev))]+=1
    stats['types']=len(oov)
    stats.update({k+'_types':len(s) for k,s in bytype.items()})
    check(stats['oov']==1549 and stats['tokens']==14223,'validation')
    write_csv(HERE/'validation_boundaries.csv',['OOV','Tách thành nhãn train','Số lần gặp chuỗi tách trong train','Có thể ghép với lân cận','Lượt validation'],
              ((*key,n) for key,n in counts.most_common()))
    write_csv(HERE/'train_boundary_variants.csv',['Nhãn ghép','Số lượt nhãn ghép','Chuỗi tách đã thấy','Số lượt chuỗi tách'],
              ((g,freq[g],group(ts),n) for g in sorted(freq) for n,ts in sorted(variants.get(g,[]),reverse=True)))
    stats['train_compound_with_attested_split']=sum(1 for g in freq if g in variants)
    stats['train_multi_surface_sentence']=sum(len(v)>1 for v in whole.values())
    print(stats)
    dump(HERE/'boundary_summary.json',dict(stats))

if __name__=='__main__':audit()
