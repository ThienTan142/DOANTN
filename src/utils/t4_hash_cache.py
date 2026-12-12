"""Per-process verification receipts for unchanged derived feature files only."""
import threading
from pathlib import Path


class VerifiedFileHash:
    def __init__(self,original):
        self.original=original;self.records={};self.lock=threading.Lock()

    @staticmethod
    def signature(path):
        s=path.stat()
        return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

    def __call__(self,path):
        path=Path(path);key=str(path.resolve())
        for _ in range(3):
            before=self.signature(path)
            with self.lock:
                old=self.records.get(key)
                if old and old[0]==before:return old[1]
            sha=self.original(path)
            after=self.signature(path)
            if before!=after:continue  # Another writer may atomically commit identical features.
            with self.lock:
                if len(self.records)>=65536:self.records.pop(next(iter(self.records)))
                self.records[key]=(after,sha)
            return sha
        raise IOError('feature cache file repeatedly changed during verification')
