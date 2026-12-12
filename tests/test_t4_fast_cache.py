"""Run existing cache corruption/parity regressions through the speed subclass."""
import test_t4_runtime as original
from src.training.t4_speed_adapter import FastDataset


class FastCacheTests(original.RuntimeCacheTests):
    def cached(self,split='train'):
        return FastDataset(self.root,split,self.vocab,cache_root=self.cache,memory_bytes=1024*1024)
