"""Trusted checkpoint inference only. CPU, strict identities, no evaluation data."""
import argparse
import json
from pathlib import Path
import sys
import time
import psutil


def run(args):
    if psutil.virtual_memory().available<1500*2**20:raise RuntimeError('RESOURCE_RAM')
    import hashlib
    import numpy as np
    import torch
    from src.models import build_model
    from src.decoding.greedy_decoder import greedy_decode
    from src.decoding.beam_search import prefix_beam_decode
    from app.catalog import verify_identity
    from app.settings import Settings
    torch.set_num_threads(2)
    if psutil.virtual_memory().available<512*2**20:raise RuntimeError('RESOURCE_RAM')
    checkpoint=Path(args.checkpoint);sidecar=checkpoint.with_name(checkpoint.name+'.sha256')
    expected=sidecar.read_text(encoding='ascii').strip()
    with checkpoint.open('rb') as source:
        if hashlib.file_digest(source,'sha256').hexdigest()!=expected:raise RuntimeError('CHECKPOINT_HASH')
        source.seek(0);payload=torch.load(source,map_location='cpu',weights_only=False)
    vocab_path=args.root/'data/vocabulary.json';vocabulary=json.loads(vocab_path.read_text(encoding='utf-8'))
    mapping=vocabulary['gloss_to_id'];identity=payload['identity']
    try:verify_identity(Settings(root=args.root),args.model,identity)
    except ValueError as e:raise RuntimeError('CHECKPOINT_IDENTITY') from e
    if vocabulary['blank_id']!=0 or sorted(mapping.values())!=list(range(1,len(mapping)+1)):
        raise RuntimeError('CHECKPOINT_IDENTITY')
    epochs=payload['epoch']
    model=build_model(args.model,len(mapping),payload['config']['training']['dropout'])
    model.load_state_dict(payload['model'],strict=True);model.eval();del payload
    features=np.load(args.features,allow_pickle=False)
    if features.shape[1:]!=(137,7) or not 1<=len(features)<=1200 or not np.isfinite(features).all():raise RuntimeError('KEYPOINT_FORMAT')
    if psutil.virtual_memory().available<512*2**20:raise RuntimeError('RESOURCE_RAM')
    started=time.monotonic()
    with torch.inference_mode():
        logits,lengths=model(torch.from_numpy(features).unsqueeze(0),torch.tensor([len(features)]))
        if not torch.isfinite(logits).all():raise RuntimeError('KEYPOINT_FORMAT')
        if args.decoder=='greedy':tokens=greedy_decode(logits,lengths)[0]
        else:tokens=prefix_beam_decode(logits[0],int(lengths[0]),beam_size=10)
    reverse={i:g for g,i in mapping.items()}
    return dict(tokens=[reverse[i] for i in tokens],inferenceMs=round((time.monotonic()-started)*1000,2),
                checkpointSha256=expected,device='cpu',checkpointEpochs=epochs)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--model',choices=('model1','model2','model3'),required=True)
    p.add_argument('--decoder',choices=('greedy','beam'),required=True);p.add_argument('--features',required=True)
    try:print(json.dumps(run(p.parse_args()),ensure_ascii=False),flush=True)
    except Exception as e:
        code=str(e) if isinstance(e,RuntimeError) and str(e) in ('RESOURCE_RAM','CHECKPOINT_HASH','CHECKPOINT_IDENTITY','KEYPOINT_FORMAT') else 'WORKER_FAILED'
        messages={'RESOURCE_RAM':'Chưa đủ RAM để nạp model. Cần ít nhất 1.500 MiB RAM trống trước khi chạy.',
                  'CHECKPOINT_HASH':'Checksum checkpoint không khớp.','CHECKPOINT_IDENTITY':'Checkpoint không tương thích vocabulary hoặc hợp đồng đặc trưng.',
                  'KEYPOINT_FORMAT':'Keypoint không đúng định dạng.','WORKER_FAILED':'Không chạy được model trong môi trường Python hiện tại.'}
        print(json.dumps(dict(error=dict(code=code,message=messages[code])),ensure_ascii=False),flush=True);sys.exit(2)
