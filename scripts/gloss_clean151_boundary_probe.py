"""Train-derived orthographic resegmentation. Simulation only, no labels exported."""
from collections import Counter,defaultdict
from scripts.gloss_clean151_oov_audit import OUT,inputs,rule,write_csv,check,guard,sha,dump
from scripts.gloss_resplit import required
import re


def probe():
    train,val,_,_=inputs()
    report=[]
    for level in (0,2):
        guard()
        corpus=[(sid,tuple(rule(g,level) for g in seq)) for k,sid,seq in train]
        # Learn all exact spans from train before searching any validation sequence.
        index=defaultdict(lambda:defaultdict(set))
        for sid,seq in corpus:
            for i in range(len(seq)):
                for j in range(i+2,len(seq)+1):
                    section=seq[i:j]
                    text=' '.join(section)
                    if re.fullmatch(r'[^\W\d_]+(?: [^\W\d_]+)+',text):
                        index[text][section].add(sid)
        for threshold in (0,2,1):
            guard()
            mapping={}
            if threshold:
                for g,options in index.items():
                    if len(options)==1:
                        choice,seen=next(iter(options.items()))
                        if len(seen)>=threshold:
                            mapping[g]=choice
            def expand(g):
                if g not in mapping:return (g,)
                return tuple(w for child in mapping[g] for w in expand(child))
            def apply(ts):
                result=tuple(part for g in ts for part in expand(g))
                check(' '.join(result)==' '.join(ts),'changed characters')
                return result
            affected_train=sum(any(x in mapping for x in ts) for _,ts in corpus)
            trainset={apply(ts) for _,ts in corpus}
            vocab={g for ts in trainset for g in ts}
            count=0
            unknown=Counter()
            affected=overlap=with_miss=0
            for k,sid,seq in val:
                t=tuple(rule(g,level) for g in seq)
                new=apply(t)
                affected+=new!=t
                overlap+=new in trainset
                unseen=[g for g in new if g not in vocab]
                unknown.update(unseen)
                count+=len(new)
                with_miss+=bool(unseen)
            report.append(dict(spelling=bool(level),min_distinct_sentence_ids=threshold,eligible_train_rules=len(mapping),
                affected_train=affected_train,affected_validation=affected,vocab=len(vocab),tokens=count,
                oov=unknown.total(),oov_rate_pct=round(100*unknown.total()/count,5),oov_types=len(unknown),
                affected_oov_clips=with_miss,identical_sequences_across_sets=overlap))
        del index
    check(report[0]['oov']==1591 and report[3]['oov']==1572,'sanity')
    write_csv(OUT/'boundary_probe.csv',list(report[0]),[list(r.values()) for r in report])
    dump(OUT/'boundary_probe.json',dict(script=sha(__file__),scenarios=report))
    for r in report:print(r)


if __name__=='__main__':
    probe()
