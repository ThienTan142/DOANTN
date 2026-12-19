"""Read-only sentence/pose audit of the frozen direct-gloss release. No model metrics."""
from collections import Counter, defaultdict
from itertools import combinations
from scripts.gloss_resplit import (AUD, EVIDENCE, check, lines, sha, guard, dump, write_csv,
                                   json, np, ROLES, evidence)
from scripts.gloss_repack import allocation
from scripts.m4v21_match import aligned, sc

HERE=AUD/'audit_sentence_numbers'
def group(seq):
    return ' | '.join(seq)

def relation(a,b):
    if a==b:return 'same'
    x,y=' '.join(a),' '.join(b)
    if x==y:return 'boundary'
    if Counter(x.split())==Counter(y.split()):return 'order'
    return 'lexical'

def dist(a,b):
    if not a:return len(b)
    # Bit-parallel unit-cost Levenshtein.
    m={}
    for i,t in enumerate(a):m[t]=m.get(t,0)|(1<<i)
    p,n,score,last=-1,0,len(a),1<<(len(a)-1)
    for t in b:
        eq=m.get(t,0)
        x=eq|n
        d=(((eq&p)+p)^p)|eq
        hp=n|~(d|p)
        hn=p&d
        score+=int(bool(hp&last))-int(bool(hn&last))
        hp=(hp<<1)|1
        p=(hn<<1)|~(x|hp)
        n=hp&x
    return score

def near(words):
    # A pair with <= k edits preserves at least one of k+1 disjoint blocks in the longer text.
    ix=defaultdict(list)
    for i,w in enumerate(sorted(words,key=lambda w:(len(w),w))):
        if i%300==0:guard()
        n=len(w)
        k=n//10
        if n<9:continue
        candidates=set()
        for j in range(k+1 if k else 0):
            b=j*n//(k+1)
            part=w[b:(j+1)*n//(k+1)]
            for x,pos in ix.get(part[:5],()):
                if len(x)>=n-k and abs(b-pos)<=k and x.startswith(part,pos):
                    candidates.add(x)
        for x in sorted(candidates):
            d=dist(w,x)
            if d<=k:yield x,w,d
        for pos in range(n-4):ix[w[pos:pos+5]].append((w,pos))

def audit_text():
    HERE.mkdir(exist_ok=True,parents=True)
    allocation()
    docs=defaultdict(list)
    literal=defaultdict(list)
    sid=defaultdict(set)
    for r in lines(AUD/'assigned.jsonl'):
        t=tuple(r['tokens'])
        row=(r['split'],r['sid'],t,r['sentence'])
        docs[r['transcript_group']].append(row)
        literal[r['sentence']].append(row)
        sid[r['sid']].add(t)
    result={'sid_conflicts':sum(len(x)>1 for x in sid.values())}
    cols=['Câu','Tập','Số clip','Số chuỗi','Phân loại','ID câu','Chuỗi gloss và số clip']
    for name,dd in [('literal',literal),('normalized',docs)]:
        types=Counter()
        out=[]
        for txt,rr in sorted(dd.items()):
            gs=Counter(x[2] for x in rr)
            if len(gs)<=1:continue
            roles={x[0] for x in rr}
            check(len(roles)==1,'split leakage')
            rel={relation(a,b) for a,b in combinations(gs,2)}
            cat='lexical' if 'lexical' in rel else 'order' if 'order' in rel else 'boundary'
            types[cat]+=1
            out.append([txt,rr[0][0],len(rr),len(gs),cat,', '.join(sorted({x[1] for x in rr})),
                        ' // '.join(f'{group(g)} ({n})' for g,n in gs.most_common())])
        result[name]=dict(unique=len(dd),groups=len(out),clips=sum(t[2] for t in out),categories=types,
                          roles=Counter(t[1] for t in out),cross_split=0)
        write_csv(HERE/(name+'.csv'),cols,out)
    pairs=[]
    for a,b,d in near(docs):
        x,y=docs[a],docs[b]
        u={s[2] for s in x}
        v={s[2] for s in y}
        if len(u|v)==1:continue
        score=1-d/max(len(a),len(b))
        cross=x[0][0]!=y[0][0]
        pairs.append([a,b,x[0][0],y[0][0],round(score*100,3),d,cross,
                      ' // '.join(map(group,sorted(u))),' // '.join(map(group,sorted(v))),
                      ','.join(sorted({r[1] for r in x})),','.join(sorted({r[1] for r in y}))])
    pairs.sort(key=lambda t:-t[4])
    write_csv(HERE/'near.csv',['Câu A','Câu B','Tập A','Tập B','Giống %','Khoảng cách','Khác tập','Gloss A','Gloss B','ID A','ID B'],pairs)
    result['near']=dict(pairs=len(pairs),cross=sum(r[6] for r in pairs),
        roles=Counter('-'.join(sorted(r[2:4])) for r in pairs),above95=sum(r[4]>=95 for r in pairs))
    dump(HERE/'sentence_summary.json',result)
    print(result,flush=True)

def pose():
    HERE.mkdir(exist_ok=True,parents=True)
    allocation()
    conflicts=evidence()
    proof=json.loads((EVIDENCE/'hits.json').read_bytes())
    check(sha(EVIDENCE/'bounds.npy')==proof['source']['bounds'] and sha('scripts/m4v21_match.py')==proof['script'],'old proof')
    info={r['key']:(tuple(r['tokens']),r['sha'],r['frames']) for r in lines(AUD/'assigned.jsonl')}
    check(len(info)==27230 and not set(info)&conflicts,'conflicts retained')
    m=[(i,k,n,h) for i,(k,_,_,_,n,h,_,_) in enumerate(lines(EVIDENCE/'meta.jsonl')) if k in info]
    check(len(m)==len(info) and all(info[k][1:]==(h,n) for i,k,n,h in m),'source slices changed')
    ids=[t[0] for t in m]
    lengths=np.array([t[2] for t in m])
    b=np.load(EVIDENCE/'bounds.npy',mmap_mode='r')[:,:,:,:14][ids]
    guard()
    pairs=list(sc.shortlist(b,lengths))
    del b
    def cached(item):
        i,k,n,h=item
        x=np.load(EVIDENCE/'shortlist'/f'{i}.npy',mmap_mode='r',allow_pickle=False)
        import hashlib
        check(hashlib.sha256(x).hexdigest()==h and x.shape==(n,137,4),'cached pose digest')
        return x
    count=Counter()
    for k,(i,j) in enumerate(pairs):
        if k%20==0:guard()
        if info[m[i][1]][0]==info[m[j][1]][0]:continue
        count['different_labels']+=1
        rough,full=aligned(cached(m[i]),cached(m[j]))
        need=(9*max(m[i][2],m[j][2])+9)//10
        count['pose_pass']+=int(rough>=need)
        count['full_pass']+=int(full>=need)
    result=dict(count,clips=len(m),total_pairs=len(m)*(len(m)-1)//2,shortlist=len(pairs),
                duplicate_hashes=len(m)-len({r[-1] for r in m}),excluded=len(conflicts))
    dump(HERE/'pose_summary.json',result)
    print(result,flush=True)
if __name__=='__main__':
    audit_text()
    pose()
