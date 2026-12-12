"""Range-read only a pinned Parquet key column before a large shard download.

This is a metadata exclusion gate. It never requests point/confidence columns,
and a skipped shard is recorded as key-column checked, not full-SHA verified.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import fsspec
import pyarrow.parquet as pq

from scripts.download_dataset import REVISION

REPO = "Haloroute/TriVis-MediaPipe"


def probe_selected_keys(item: dict, wanted: set[str], *, url: str | None = None) -> dict:
    source = url or f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{item['path']}"
    selected = 0
    rows = 0
    digest = hashlib.sha256()
    seen = set()
    with fsspec.open(source, "rb", block_size=2**20, cache_type="readahead").open() as handle:
        if handle.size != item["bytes"]:
            raise IOError(f"remote Parquet size differs from pinned inventory: {item['path']}")
        parquet = pq.ParquetFile(handle)
        if "key" not in parquet.schema_arrow.names:
            raise ValueError("Parquet key column missing")
        for batch in parquet.iter_batches(batch_size=128, columns=["key"], use_threads=False):
            for key in batch.column(0).to_pylist():
                if not isinstance(key, str) or key in seen:
                    raise ValueError(f"missing/duplicate source key in {item['path']}")
                seen.add(key)
                digest.update(key.encode("utf-8") + b"\n")
                selected += int(key in wanted)
                rows += 1
        if rows != parquet.metadata.num_rows:
            raise IOError("key-column row count differs from Parquet footer")
    return {"source_shard": Path(item["path"]).name,
            "source_revision": REVISION,
            "source_sha256": item["sha256"],
            "source_sha_status": "pinned_inventory_not_downloaded",
            "remote_size_bytes": item["bytes"],
            "key_column_sha256": digest.hexdigest(),
            "rows_key_column": rows,
            "selected_keys": selected,
            "test_tensors_used": False,
            "scope": "train_validation_key_metadata_only"}
