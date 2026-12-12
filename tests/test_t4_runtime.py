"""Cache and scheduling regressions; synthetic fixture only, no held-out data."""
import hashlib
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.kaggle_parallel_train import assignment
from src.data.dataset import CompactDataset
from src.utils.feature_cache import CachedCompactDataset


class RuntimeCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root/'shards').mkdir()
        raw = np.random.default_rng(3).random((15, 137, 4), dtype=np.float32)
        path = self.root/'shards/a.float32.npy'
        np.save(path, raw)
        self.original_bytes = path.read_bytes()
        self.vocab = self.root/'vocab.json'
        self.vocab.write_text(json.dumps({'blank_id': 0, 'gloss_to_id': {'A': 1}}))
        records = [dict(key='train/a', split='train', frames=8, frame_offset=0, glosses=['A', 'A']),
                   dict(key='validation/b', split='validation', frames=7, frame_offset=8,
                        glosses=['UNKNOWN'])]
        hashes = {r['key']: hashlib.sha256(raw[r['frame_offset']:r['frame_offset']+r['frames']].tobytes()).hexdigest()
                  for r in records}
        (self.root/'shards/a.float32.manifest.json').write_text(json.dumps(
            {'dtype': 'float32', 'samples': records, 'sample_sha256': hashes}))
        self.cache = self.root/'runtime_cache'

    def tearDown(self):
        self.temporary.cleanup()

    def cached(self, split='train'):
        return CachedCompactDataset(self.root, split, self.vocab, cache_root=self.cache,
                                    memory_bytes=1024*1024)

    def test_cache_is_bitwise_identical_and_does_not_modify_source(self):
        original = CompactDataset(self.root, 'train', self.vocab)[0]
        cache = self.cached()
        for _ in range(2):
            got = cache[0]
            self.assertTrue(torch.equal(original['features'], got['features']))
            self.assertEqual(original['ids'], got['ids'])
            self.assertEqual(original['glosses'], got['glosses'])
        self.assertEqual(cache.cache_counts['misses'], 1)
        self.assertEqual(cache.cache_counts['memory_hits'], 1)
        self.assertEqual((self.root/'shards/a.float32.npy').read_bytes(), self.original_bytes)
        other = self.cached()
        self.assertTrue(torch.equal(other[0]['features'], original['features']))
        self.assertEqual(other.cache_counts['disk_hits'], 1)

    def test_returned_tensor_cannot_corrupt_cache(self):
        cache = self.cached()
        expected = cache[0]['features'].clone()
        cache[0]['features'].zero_()
        self.assertTrue(torch.equal(cache[0]['features'], expected))

    def test_validation_oov_and_repeated_targets_are_preserved(self):
        self.assertEqual(self.cached()[0]['ids'], [1, 1])
        self.assertEqual(self.cached('validation')[0]['ids'], [None])

    def test_corrupt_cache_fails_closed(self):
        cache = self.cached()
        cache[0]
        path = next(cache.cache_root.glob('*.npy'))
        path.write_bytes(b'broken')
        with self.assertRaises(IOError):
            self.cached()[0]

    def test_two_writers_for_the_same_sample_are_safe(self):
        writers = [self.cached(), self.cached()]
        barrier = threading.Barrier(2)
        write_text = Path.write_text

        def synchronized_write(path, *args, **kwargs):
            result = write_text(path, *args, **kwargs)
            if path.suffix == '.hash':
                barrier.wait(timeout=5)
            return result

        with patch.object(Path, 'write_text', synchronized_write):
            with ThreadPoolExecutor(max_workers=2) as pool:
                outputs = list(pool.map(lambda dataset: dataset[0], writers))
        self.assertTrue(torch.equal(outputs[0]['features'], outputs[1]['features']))
        self.assertTrue(torch.equal(self.cached()[0]['features'], outputs[0]['features']))


class ParallelSchedulingTests(unittest.TestCase):
    def test_initial_two_models_use_distinct_gpus(self):
        self.assertEqual(assignment(['model1', 'model2', 'model3'], {}),
                         [(0, 'model1'), (1, 'model2')])

    def test_third_model_uses_first_free_gpu(self):
        self.assertEqual(assignment(['model3'], {0: object()}), [(1, 'model3')])
        self.assertEqual(assignment(['model3'], {1: object()}), [(0, 'model3')])

    def test_no_duplicate_while_both_gpus_are_busy(self):
        self.assertEqual(assignment(['model3'], {0: object(), 1: object()}), [])


if __name__ == '__main__':
    unittest.main()
