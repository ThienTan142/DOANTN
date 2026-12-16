"""Load only the new direct-gloss development folder for the existing m4.engine.Run."""
import json
import math
import re
from pathlib import Path
from m4.data import check, guard, identity, sha

ID = 'FRONT_DIRECT_GLOSS_B_801010_R1'
SPLITS = ('train','validation')


def prepare(root, manifest_sha, verify_shards=True):
    return _read(root, manifest_sha, verify_shards, ID, Path(root)/'shards')


def prepare_end(root, manifest_sha, shards, verify_shards=True):
    """Explicit opt-in to the sentence-ending text overlay, paired with the original development arrays."""
    return _read(root, manifest_sha, verify_shards, 'DIRECT_END_801010_R1', Path(shards))


def prepare_suffix(root, manifest_sha, shards, verify_shards=True):
    """Load the per-gloss suffix policy on the unchanged development keypoints."""
    return _read(root, manifest_sha, verify_shards, 'DIRECT_SUFFIX_801010_R1', Path(shards))


def _read(root, manifest_sha, verify_shards, name_expected, folder):
    guard()
    root=Path(root)
    p=root/'DIRECT_MANIFEST.json'
    check(sha(p)==manifest_sha,'manifest hash')
    m=json.loads(p.read_bytes())
    check(m['name']==name_expected and m['test_included'] is False and
          set(m['files'])=={'train.jsonl','validation.jsonl','units.json'},'wrong dataset')
    for name,h in m['files'].items():
        check(sha(root/name)==h,'index digest '+name)

    check(set(a.name for a in folder.iterdir())==set(m['shards']),'unexpected or missing shard')
    for name,h in m['shards'].items():
        check(re.fullmatch(r'(train|validation)_\d{4}\.npy',name) and not (folder/name).is_symlink(),'development only')
        if verify_shards:
            guard()
            check(sha(folder/name)==h,'shard hash '+name)
    u=json.loads((root/'units.json').read_bytes())
    check(set(u)=={'blank_id','gloss_to_id','train_sha256'} and u['blank_id']==0 and
          u['train_sha256']==m['files']['train.jsonl'],'train binding')
    ids=u['gloss_to_id']
    vocab=sorted(ids)
    check([ids[g] for g in vocab]==list(range(1,len(vocab)+1)) and len(vocab)+1==m['classes'],'noncontiguous classes')
    check(all(w and not {'▁','␠','|'}.intersection(w) for w in vocab),'unexpected boundary')
    parts=[]
    keys=set()
    hashes=set()
    seen=set()
    for part in SPLITS:
        rows=[]
        with (root/(part+'.jsonl')).open(encoding='utf8') as f:
            for i,l in enumerate(f):
                if i%400==0:guard()
                r=json.loads(l)
                key=r['key']
                check(r['split']==part and r['file'] in m['shards'] and r['file'].startswith(part+'_')
                      and r['fps']==30 and r['offset']>=0, 'invalid development slice')
                check(key not in keys and r['sha'] not in hashes,'duplicate')
                keys.add(key)
                hashes.add(r['sha'])
                seq=tuple(r['tokens'])
                check(seq and r['frames']>=len(seq)+sum(a==b for a,b in zip(seq,seq[1:])), 'CTC infeasible')
                if part=='train':
                    check(r['target_ids']==[ids[w] for w in seq] and
                          tuple(vocab[j-1] for j in r['target_ids'])==seq,'label round trip')
                    check(math.isfinite(r['weight']) and r['weight']>0,'sampling')
                    seen.update(seq)
                else:
                    check('target_ids' not in r and 'weight' not in r,'validation must retain full text')
                r['tokens']=seq
                rows.append(r)
        check(len(rows)==m['counts'][part],'count mismatch')
        parts.append(rows)
    check(seen==set(ids),'vocabulary scope')
    train,val=parts
    for column in ('component','sid','tokens'):
        check(not {r[column] for r in train}.intersection(r[column] for r in val),'repeat '+column)
    stats=dict(index=manifest_sha,train=len(train),validation=len(val),classes=len(ids)+1,glosses=len(ids),
               train_tokens=sum(len(r['tokens']) for r in train),validation_tokens=sum(len(r['tokens']) for r in val),
               oov=sum(t not in seen for r in val for t in r['tokens']),
               oov_clips=sum(any(t not in seen for t in r['tokens']) for r in val),
               blank=0,test_used=False,target='direct_gloss')
    stats['fingerprint']=identity(stats)
    return train,val,vocab,stats
