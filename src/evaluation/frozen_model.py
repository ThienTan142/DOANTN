"""Strict evaluation-only load of a validation-selected checkpoint."""
import hashlib
from pathlib import Path


def load(root,p,variant):
    import torch
    import yaml
    from src.models import build_model
    choice=p['models'][variant];path=Path(root)/f'checkpoints/{variant}/best.pt'
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=choice['checkpoint_sha256']:raise ValueError('Frozen checkpoint SHA changed')
        f.seek(0);state=torch.load(f,map_location='cpu',weights_only=False)
    for key,value in dict(variant=variant,vocabulary_sha256=p['identities']['vocabulary'],split_report_sha256=p['identities']['split_report'],
        training_config_sha256=p['identities']['base_config'],source_revision=p['source_revision'],feature_contract=p['feature_contract']).items():
        if state['identity'].get(key)!=value:raise ValueError('Checkpoint semantic identity differs: '+key)
    if state['epoch']!=choice['selected_epoch'] or abs(state['best_wer']-choice['validation_wer'])>1e-10:raise ValueError('Checkpoint differs from validation selection evidence')
    import json
    vocabulary=json.loads((Path(root)/'data/vocabulary.json').read_text(encoding='utf-8'))
    mapping=vocabulary['gloss_to_id']
    if vocabulary['blank_id']!=0 or sorted(mapping.values())!=list(range(1,len(mapping)+1)):raise ValueError('Vocabulary/blank mapping invalid')
    config=yaml.safe_load((Path(root)/'configs/base.yaml').read_text())
    model=build_model(variant,len(mapping),config['training']['dropout']);model.load_state_dict(state['model'],strict=True)
    del state
    return model.cuda().eval()
