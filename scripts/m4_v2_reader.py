"""V2 development reader. No test branch. Requires NumPy, a private index and the original 137-point shard folder."""
import hashlib,json,re
from pathlib import Path
import numpy as np

def read_manifest(root,part):
    if part not in ('train','validation'):raise ValueError('development only')
    with (Path(root)/(part+'.jsonl')).open(encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['split']!=part or not re.fullmatch(r'shard_\d+-train\.float32\.npy',row['file']):
                raise ValueError('unexpected source')
            yield row

def raw137(shards,row):
    if row.get('split') not in ('train','validation') or not re.fullmatch(r'shard_\d+-train\.float32\.npy',row['file']):
        raise ValueError('development only')
    p=Path(shards)/row['file']
    if p.resolve().parent!=Path(shards).resolve():raise ValueError('shard path')
    data=np.load(p,mmap_mode='r',allow_pickle=False)
    i,n=row['offset'],row['frames']
    if i<0 or n<=0 or i+n>len(data):raise ValueError('invalid interval')
    x=data[i:i+n].copy()
    if x.shape!=(n,137,4) or x.dtype!=np.float32 or hashlib.sha256(x).hexdigest()!=row['sha']:
        raise ValueError('feature mismatch')
    return x

def ctc_ids(row,units,mode='gloss'):
    if row['split']!='train':raise ValueError('Use original normalized references on validation, including all OOV')
    if mode not in ('gloss','bpe2048'):raise ValueError('mode')
    labels=units['gloss_to_id'] if mode=='gloss' else units['bpe_to_id']
    if mode=='gloss':return [labels[g] for g in row['tokens']]
    return [labels[u] for g in row['tokens'] for u in units['train_pieces'][g]]

def recover_glosses(ids,units,mode='gloss'):
    """Decode already CTC-collapsed positive IDs. Reject malformed predictions visibly."""
    if mode not in ('gloss','bpe2048'):raise ValueError('mode')
    table=units['gloss_to_id'] if mode=='gloss' else units['bpe_to_id']
    inv={v:k for k,v in table.items()}
    decoded=[inv[i] for i in ids]
    if mode=='gloss' or not decoded:return decoded
    s=''.join(decoded)
    if not s.startswith('▁'):raise ValueError('invalid BPE start, count as a decoding error')
    glosses=s[1:].replace('␠',' ').split('▁')
    if not all(g.strip() for g in glosses):raise ValueError('empty BPE gloss')
    return glosses
