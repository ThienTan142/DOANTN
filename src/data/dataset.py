"""Lazy compact 137x4 shard reader; FP32 feature materialization per sample."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data import Sampler

from src.data.compact import materialize_features


def manifest_fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    manifests = sorted((root / "shards").glob("*.manifest.json"))
    if not manifests:
        raise ValueError("no completed compact shard manifests")
    for path in manifests:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


class CompactDataset(Dataset):
    def __init__(self, root: Path, split: str, vocab_path: Path,
                 *, allow_final_test: bool = False):
        if split not in ("train", "validation", "test") or (split == "test" and not allow_final_test):
            raise ValueError("test locked until final protocol freeze")
        self.root = root
        self.split = split
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        if vocab["blank_id"] != 0:
            raise ValueError("blank ID mismatch")
        self.gloss_to_id = vocab["gloss_to_id"]
        self.records = []
        seen = set()
        for manifest_path in sorted((root / "shards").glob("*.manifest.json")):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            npy_path = manifest_path.with_name(manifest_path.name.replace(".manifest.json", ".npy"))
            if manifest["samples"] and not npy_path.is_file():
                raise FileNotFoundError(npy_path)
            for item in manifest["samples"]:
                key = item["key"]
                if key in seen:
                    raise ValueError(f"duplicate key across compact shards: {key}")
                seen.add(key)
                if item["split"] == split:
                    self.records.append({**item, "processed_shard": npy_path,
                                         "storage_dtype": manifest["dtype"],
                                         "sample_sha256": manifest["sample_sha256"][key]})
        if not self.records:
            raise ValueError(f"no compact samples in {split}")
        self.records.sort(key=lambda row: row["key"])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        item = self.records[index]
        shard = np.load(item["processed_shard"], mmap_mode="r", allow_pickle=False)
        start = item["frame_offset"]
        end = start + item["frames"]
        compact = np.asarray(shard[start:end])
        if compact.shape != (item["frames"], 137, 4):
            raise ValueError(f"compact shape mismatch: {item['key']}")
        if hashlib.sha256(compact.tobytes(order="C")).hexdigest() != item["sample_sha256"]:
            raise IOError(f"sample checksum mismatch: {item['key']}")
        features = materialize_features(compact)
        ids = [self.gloss_to_id.get(token) for token in item["glosses"]]
        if self.split == "train" and any(value is None for value in ids):
            raise ValueError("train target contains OOV")
        return {"features": torch.from_numpy(features), "glosses": item["glosses"],
                "ids": ids, "key": item["key"], "frames": item["frames"]}


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Deterministic per-epoch shuffle with locally length-sorted micro-batches."""
    def __init__(self, records: list[dict], batch_size: int, seed: int,
                 epoch: int, window: int = 64):
        if batch_size < 1 or window < batch_size:
            raise ValueError("invalid length-bucket settings")
        self.records = records
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = epoch
        self.window = window

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.records)))
        rng.shuffle(indices)
        batches = []
        for start in range(0, len(indices), self.window):
            local = sorted(indices[start:start+self.window],
                           key=lambda i: self.records[i]["frames"])
            batches.extend(local[i:i+self.batch_size]
                           for i in range(0, len(local), self.batch_size))
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        n = len(self.records)
        full, remainder = divmod(n, self.window)
        return full * ((self.window + self.batch_size - 1) // self.batch_size) + \
            ((remainder + self.batch_size - 1) // self.batch_size if remainder else 0)
