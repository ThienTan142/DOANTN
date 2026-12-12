"""Kaggle-only opt-in coalescing; no configuration or architecture rewrite."""
import json
import os
from pathlib import Path

import torch

from scripts import train
from src.training.t4_microbatch_adapter import install, require_profile
from src.utils.cloud_package import file_sha
from src.utils.feature_cache import CachedCompactDataset


if __name__ == '__main__':
    import sys
    root = Path(__file__).resolve().parents[1]
    variant = sys.argv[1]
    storage = Path(sys.argv[sys.argv.index('--storage-root')+1])
    proof = json.loads((root/'reports/CLOUD_CACHE_PARITY.json').read_text())
    assert proof['status'] == 'PASS' and proof['max_feature_error'] == 0.0
    assert proof['cache_source_sha256'] == file_sha(root/'src/utils/feature_cache.py')
    selected = require_profile(root, variant, storage)
    torch.set_num_threads(2)
    train.CompactDataset = CachedCompactDataset
    install(train, selected)
    print('T4_COALESCE_START', json.dumps({'model': variant,
          'physical_gpu': os.environ['CUDA_VISIBLE_DEVICES'], 'maximum_microbatch': selected,
          'effective_batch': 16, 'sample_schedule_unchanged': True,
          'bitwise_old_trajectory_claimed': False, 'test_used': False}), flush=True)
    train.main()
