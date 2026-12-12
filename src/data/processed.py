"""Processed feature dataset; variable lengths and train-only vocabulary."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ProcessedDataset(Dataset):
    def __init__(self, root: Path, split: str, vocab_path: Path, *, allow_final_test: bool = False):
        if split not in ("train", "validation", "test") or (split == "test" and not allow_final_test):
            raise ValueError("test locked until final protocol freeze")
        self.root = root
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        if vocab["blank_id"] != 0:
            raise ValueError("blank ID must be 0")
        self.gloss_to_id = vocab["gloss_to_id"]
        self.records = []
        for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["split"] == split:
                self.records.append(record)
        if not self.records:
            raise ValueError(f"no prepared {split} samples")
        if len({r["key"] for r in self.records}) != len(self.records):
            raise ValueError("duplicate prepared key")
        self.split = split

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        path = self.root / record["relative_path"]
        with np.load(path, allow_pickle=False) as archive:
            features = archive["features"].copy()
        if features.ndim != 3 or features.shape[1:] != (137, 7):
            raise ValueError(f"bad processed shape: {path}")
        if not np.isfinite(features).all() or features.shape[0] != record["frames"]:
            raise ValueError(f"bad processed content: {path}")
        tokens = record["glosses"]
        ids = [self.gloss_to_id.get(token) for token in tokens]
        if self.split == "train" and any(i is None for i in ids):
            raise ValueError("train target has OOV gloss")
        return {"features": torch.from_numpy(features), "glosses": tokens, "ids": ids,
                "key": record["key"]}


def collate(items: list[dict]) -> dict:
    lengths = torch.tensor([len(item["features"]) for item in items], dtype=torch.long)
    x = torch.zeros((len(items), int(lengths.max()), 137, 7), dtype=torch.float32)
    for i, item in enumerate(items):
        x[i, :lengths[i]] = item["features"]
    return {"x": x, "lengths": lengths, "items": items}
