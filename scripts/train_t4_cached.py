"""Original numerical trainer with an optional verified, lossless input cache."""
import json
import os
from pathlib import Path

import torch

from scripts import train
from src.utils.cloud_package import file_sha
from src.utils.feature_cache import CachedCompactDataset


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    proof = json.loads((root/'reports/CLOUD_CACHE_PARITY.json').read_text())
    assert proof['status'] == 'PASS' and proof['max_feature_error'] == 0.0
    assert proof['cache_source_sha256'] == file_sha(root/'src/utils/feature_cache.py')
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'T4' in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    train.CompactDataset = CachedCompactDataset
    print('T4_RUNTIME_CACHE', json.dumps({'physical_gpu': os.environ['CUDA_VISIBLE_DEVICES'],
          'logical_gpu_count': 1, 'effective_batch': 16, 'micro_batch': 2,
          'precision': 'FP16_model_FP32_CTC', 'numerical_trainer_unchanged': True}), flush=True)
    train.main()
