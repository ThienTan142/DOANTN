"""Convert selected Front keypoint rows to compact, resumable 137x7 NPZ.

Reads only whitelist keys at the Arrow scanner API. Parquet may physically
read shared row groups containing other views; no rows outside train/val are
emitted. Do not run until source rights and privacy protocol are reviewed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds

from scripts.audit_dataset import tokenize_gloss
from scripts.download_dataset import require_rights, sha
from src.data.keypoints import prepare_sequence
from src.data.csv_io import annotation_rows

ROOT = Path(__file__).resolve().parents[1]
POINT_COLUMNS = ["pose_pts", "pose_conf", "face_pts", "face_conf", "left_hand_pts",
                 "left_hand_conf", "right_hand_pts", "right_hand_conf"]


def load_whitelist(split_dir: Path, *, include_test: bool = False) -> dict[str, dict]:
    result = {}
    for split in (("train", "validation", "test") if include_test else ("train", "validation")):
        for row in annotation_rows(split_dir / f"{split}.csv",
                                   {"Sentence_video_path", "Sign_sentence", "ID_sentence", "ID_video",
                                    "scene", "group", "view"}):
            key = "train/" + row["Sentence_video_path"]
            if key in result:
                raise ValueError(f"duplicate key across splits: {key}")
            result[key] = {**row, "split": split}
    return result


def convert_rows(shard: Path, whitelist: dict[str, dict], output: Path,
                 manifest: Path) -> dict[str, int]:
    output.mkdir(parents=True, exist_ok=True)
    completed = {}
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            completed[row["key"]] = row
    counters = {"seen_whitelist": 0, "written": 0, "resumed": 0}
    data = ds.dataset(shard, format="parquet")
    required = set(POINT_COLUMNS + ["key", "metadata", "duration", "fps"])
    if not required.issubset(data.schema.names):
        raise ValueError(f"missing parquet fields: {required - set(data.schema.names)}")
    scanner = data.scanner(columns=list(required), filter=ds.field("key").isin(list(whitelist)),
                           batch_size=1)
    for batch in scanner.to_batches():
        if batch.num_rows == 0:
            continue
        row = batch.to_pylist()[0]
        key = row["key"]
        expected = whitelist[key]
        counters["seen_whitelist"] += 1
        if key in completed:
            old = completed[key]
            target = output / old["relative_path"]
            if not target.is_file() or sha(target) != old["sha256"]:
                raise IOError(f"bad existing processed sample: {key}")
            counters["resumed"] += 1
            continue
        meta = json.loads(row["metadata"])
        if meta["view"] != "front" or str(meta["id_sentence"]) != expected["ID_sentence"]:
            raise ValueError(f"metadata identity mismatch: {key}")
        if meta["scene"] != expected["scene"] or meta["group"] != expected["group"]:
            raise ValueError(f"scene/group mismatch: {key}")
        glosses = tokenize_gloss(expected["Sign_sentence"])
        if meta.get("glosses") != glosses:
            raise ValueError(f"gloss mismatch: {key}")
        if not isinstance(row["fps"], (float, int)) or row["fps"] <= 0:
            raise ValueError(f"bad fps: {key}")
        tensor = prepare_sequence({name: np.asarray(row[name]) for name in POINT_COLUMNS})
        if tensor.shape[0] != row["duration"]:
            raise ValueError(f"duration mismatch: {key}")
        relative = Path(expected["split"]) / (hashlib.sha256(key.encode()).hexdigest() + ".npz")
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"unindexed processed file: {target}")
        temporary = target.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, features=tensor)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        record = {"key": key, "split": expected["split"], "relative_path": relative.as_posix(),
                  "sha256": sha(target), "frames": len(tensor), "fps": row["fps"],
                  "glosses": glosses, "source_shard": shard.name,
                  "valid_fraction": float((tensor[:, :, 3] > 0).mean())}
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        completed[key] = record
        counters["written"] += 1
    return counters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--rights-record", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--final-freeze", type=Path)
    args = parser.parse_args()
    require_rights(args.rights_record)
    if args.include_test:
        if not args.final_freeze or not json.loads(args.final_freeze.read_text(encoding="utf-8")).get("approved"):
            raise PermissionError("test preprocessing requires approved final protocol freeze")
    print(convert_rows(args.shard, load_whitelist(args.split_dir, include_test=args.include_test), args.output,
                       args.output / "manifest.jsonl"))


if __name__ == "__main__":
    main()
