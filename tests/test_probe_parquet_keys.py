import hashlib

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.probe_parquet_keys import probe_selected_keys


def test_range_probe_reads_only_key_metadata(tmp_path):
    path = tmp_path / "source.parquet"
    pq.write_table(pa.table({"key": ["train/front.mp4", "train/side.mp4"],
                             "pose_pts": [b"irrelevant", b"irrelevant"]}), path)
    item = {"path": "data/source.parquet", "bytes": path.stat().st_size,
            "sha256": "pinned-only"}
    result = probe_selected_keys(item, {"train/front.mp4"}, url=str(path))
    assert result["selected_keys"] == 1 and result["rows_key_column"] == 2
    assert result["source_sha_status"] == "pinned_inventory_not_downloaded"
    assert result["key_column_sha256"] == hashlib.sha256(
        b"train/front.mp4\ntrain/side.mp4\n").hexdigest()
