"""Optional lossless runtime cache; original shards and feature code stay immutable."""
import hashlib
import json
import os
import shutil
from collections import OrderedDict
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from src.data.dataset import CompactDataset
from src.utils.cloud_package import file_sha


class CachedCompactDataset(CompactDataset):
    def __init__(self, *args, cache_root=None, memory_bytes=256*2**20, **kwargs):
        super().__init__(*args, **kwargs)
        root = Path(__file__).resolve().parents[2]
        identity = hashlib.sha256()
        for name in ('src/data/compact.py', 'src/data/keypoints.py', 'configs/keypoints.yaml'):
            identity.update((root/name).read_bytes())
        base = cache_root or os.environ.get('DOANTN_FEATURE_CACHE', '/kaggle/temp/doantn_features')
        self.cache_root = Path(base)/identity.hexdigest()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.memory_bytes = memory_bytes
        self._memory = OrderedDict()
        self._bytes = 0
        self.cache_counts = {'memory_hits': 0, 'disk_hits': 0, 'misses': 0}

    def __getitem__(self, index):
        record = self.records[index]
        identity = record['sample_sha256']
        if identity in self._memory:
            value = self._memory.pop(identity)
            self._memory[identity] = value
            self.cache_counts['memory_hits'] += 1
        else:
            path = self.cache_root/(identity+'.npy')
            sidecar = path.with_suffix('.sha256')
            if path.is_file() and sidecar.is_file():
                if file_sha(path) != sidecar.read_text().strip():
                    raise IOError('derived feature cache checksum mismatch')
                value = np.load(path, allow_pickle=False)
                if value.dtype != np.float32 or value.shape != (record['frames'], 137, 7):
                    raise ValueError('derived feature cache contract mismatch')
                if not np.isfinite(value).all():
                    raise ValueError('nonfinite derived feature cache')
                self.cache_counts['disk_hits'] += 1
            else:
                value = super().__getitem__(index)['features'].numpy()
                self.cache_counts['misses'] += 1
                if shutil.disk_usage(self.cache_root).free > value.nbytes+2*2**30:
                    temporary = path.with_name(path.name+'.'+uuid4().hex)
                    with temporary.open('wb') as stream:
                        np.save(stream, value, allow_pickle=False)
                    digest = file_sha(temporary)
                    hash_temp = temporary.with_name(temporary.name+'.hash')
                    hash_temp.write_text(digest)
                    os.replace(temporary, path)
                    os.replace(hash_temp, sidecar)
            if value.nbytes <= self.memory_bytes:
                while self._memory and self._bytes+value.nbytes > self.memory_bytes:
                    _, removed = self._memory.popitem(last=False)
                    self._bytes -= removed.nbytes
                self._memory[identity] = value
                self._bytes += value.nbytes
        ids = [self.gloss_to_id.get(token) for token in record['glosses']]
        if self.split == 'train' and any(i is None for i in ids):
            raise ValueError('train target contains OOV')
        return {'features': torch.from_numpy(value.copy()), 'glosses': record['glosses'],
                'ids': ids, 'key': record['key'], 'frames': record['frames']}
