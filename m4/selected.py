"""Pinned inference contract for the selected model. No tokenizer or trainer."""
from pathlib import Path
import json
from .data import sha, guard, check, identity

NAME = 'model'
EPOCH = 22
CLASSES = 9366
CHUNK = 15
DEV = 'e72e18d2e4064b128e41c5392cea5e9503bfeac71e2ba4f47d7c8afb28c44736'
TRAIN = '0c1ddadf8e752ee7aa5dd83783ad9673809c9c3a50f82a5501512661a3fc7cfd'
VALID = 'bef792a839f05a0d2c9381603eb52ceebee3cca66e5746061c64adce4ce0f4cd'
MODEL = Path(__file__).resolve().parents[1]/'checkpoints'/'model'
FILES = {
    'model.pt': '435bebbac55cce9d1741873b8552d49a16f533e750e162bba3d5fb0e5ab836fc',
    'config.json':'d8191e2927e58da47df3b92852598c60b8e1a94ee3e6e4cb3f621dad40abd14e',
    'dataset.json':'5c49d87531fc3bf387b5f5336f8e6dc37d9a9805c25baa4976cb33f0c12d59e8',
    'vocab.json':'c4ba565525fb689871e8b06ec994e1ce3bad233e9d3e96bda088d69476b7a93d',
    'history.json':'5b2ff866f8c5d225e3727a7802a7d0a0a8908e9a2f9ebc309898943354ce4194',
}

def verify(folder=MODEL):
    for name, digest in FILES.items():
        path=folder/name
        check(path.is_file() and not path.is_symlink() and sha(path)==digest, 'Tệp model thiếu hoặc sai SHA-256: '+name)
    cfg,data,vocab,hist=[json.loads((folder/(name+'.json')).read_bytes())
                         for name in ('config','dataset','vocab','history')]
    check(cfg['target']=='direct_gloss' and cfg['blank']==0 and cfg['chunk_eval']==CHUNK and
          cfg['classes']==len(vocab)+1==CLASSES and len(set(vocab))==len(vocab) and
          cfg['split_manifest']==data['index']==DEV,'DirectGloss contract')
    check([x['epoch'] for x in hist]==list(range(1,26)) and
          min(hist,key=lambda x:x['validation']['wer'])['epoch']==EPOCH,'E22 selection')
    return vocab,identity([cfg,data['fingerprint'],vocab]),hist[EPOCH-1]['validation']['wer']

def load_selected(folder=MODEL,device='cpu'):
    guard(1500)
    vocab,binding,wer=verify(folder)
    import torch
    from .model import M4
    torch.set_num_threads(2)
    payload=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    check(payload['binding']==binding and payload['epoch']==EPOCH and payload['wer']==wer,'E22 binding')
    net=M4(CLASSES)
    net.load_state_dict(payload['weights'],strict=True)
    check(net.left==120 and sum(p.numel() for p in net.parameters())==7313174,'model architecture')
    del payload
    guard()
    return net.eval().to(device),vocab

def decode(ids,vocab):
    """Stream.emit already merges adjacent repeats and removes blank, across chunks."""
    out=[]
    for i in ids:
        check(type(i) is int and 1<=i<=len(vocab),'Invalid emitted gloss ID')
        out.append(vocab[i-1])
    return out
