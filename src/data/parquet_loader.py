"""Bounded Parquet metadata pass followed by selected-row tensor iteration.

The view decision is taken from JSON metadata, never filename text. Arrow
filtering is a logical row filter; physical row-group I/O is implementation
dependent and must be measured on a permitted source pilot.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Iterator

import pyarrow.dataset as ds
import pyarrow.parquet as pq

from scripts.audit_dataset import tokenize_gloss
from src.data.arrow_numpy import tensor_from_scalar

POINT_COLUMNS = ("pose_pts", "pose_conf", "face_pts", "face_conf",
                 "left_hand_pts", "left_hand_conf", "right_hand_pts", "right_hand_conf")


def scan_front_metadata(shard: Path, whitelist: dict[str, dict]) -> list[dict]:
    dataset = ds.dataset(shard, format="parquet")
    metadata_cols = {"key", "metadata", "duration", "fps"}
    if not metadata_cols.issubset(dataset.schema.names):
        raise ValueError(f"missing Parquet metadata columns: {metadata_cols - set(dataset.schema.names)}")
    selected = []
    seen = set()
    scanner = dataset.scanner(columns=sorted(metadata_cols), batch_size=128,
                              batch_readahead=1, fragment_readahead=1, use_threads=False)
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            key = row["key"]
            if key not in whitelist:
                continue
            expected = whitelist[key]
            meta = json.loads(row["metadata"])
            if meta.get("view") != "front" or expected.get("view", "front").lower() != "front":
                raise ValueError(f"Front view mismatch: {key}")
            if key in seen:
                raise ValueError(f"duplicate sample key in shard: {key}")
            seen.add(key)
            if str(meta.get("id_sentence")) != expected["ID_sentence"]:
                raise ValueError(f"sentence ID mismatch: {key}")
            if str(meta.get("id_video")) != expected["ID_video"]:
                raise ValueError(f"take ID mismatch: {key}")
            if meta.get("scene") != expected["scene"] or meta.get("group") != expected["group"]:
                raise ValueError(f"scene/group mismatch: {key}")
            glosses = tokenize_gloss(expected["Sign_sentence"])
            raw_glosses = meta.get("glosses")
            if not isinstance(raw_glosses, list) or not all(isinstance(g, str) for g in raw_glosses):
                raise ValueError(f"invalid gloss metadata: {key}")
            metadata_glosses = [unicodedata.normalize("NFC", g.strip()) for g in raw_glosses]
            if metadata_glosses != glosses:
                raise ValueError(f"gloss mismatch: {key}")
            frames = row["duration"]
            fps = row["fps"]
            if not isinstance(frames, int) or frames < 1 or not isinstance(fps, (float, int)) or fps <= 0:
                raise ValueError(f"invalid duration/fps: {key}")
            selected.append({"key": key, "frames": frames, "fps": float(fps),
                             "glosses": glosses, "scene": meta["scene"],
                             "view": "front", "sentence_id": expected["ID_sentence"],
                             "take_id": expected["ID_video"], "split": expected["split"]})
    return selected


def iter_selected_tensors(shard: Path, keys: set[str], *, native: bool = True) -> Iterator[tuple[str, dict]]:
    if not keys:
        return
    parquet = pq.ParquetFile(shard)
    columns = ["key", *POINT_COLUMNS]
    if not set(columns).issubset(parquet.schema_arrow.names):
        raise ValueError("Parquet keypoint columns do not match pinned schema")
    # A dataset filter against nested columns materialized over 2 GiB on the
    # first real single-row-group shard. ParquetFile keeps a bounded record
    # batch. Inspect only the key before converting any selected row to Python.
    # Parquet row-group I/O may still decode unselected pages internally; those
    # rows are never converted, analyzed, or used for storage decisions here.
    for batch in parquet.iter_batches(batch_size=1, columns=columns, use_threads=False):
        key = batch.column(0)[0].as_py()
        if key not in keys:
            continue
        if native:
            row = {name: tensor_from_scalar(batch.column(i)[0])
                   for i, name in enumerate(columns) if name != "key"}
        else:
            row = batch.to_pylist()[0]
            if row.pop("key") != key:
                raise AssertionError("Parquet key changed during materialization")
        yield key, row
