import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.compress_dataset import process_shard
from scripts.benchmark_real_storage import benchmark
from scripts.benchmark_cpu_data import benchmark as benchmark_cpu
from scripts.download_dataset import REVISION
from scripts.validate_dataset import validate
from src.data.compact import materialize_features
from src.data.dataset import CompactDataset


def test_one_shard_memmap_and_resume(tmp_path):
    def row(key, view, video):
        result = {"key": key, "duration": 3, "fps": 30.0,
                  "metadata": json.dumps({"view": view, "id_sentence": 1, "id_video": video,
                                           "scene": "lab", "group": "group1", "glosses": ["TÔI"]})}
        for part, count in (("pose", 33), ("face", 478), ("left_hand", 21), ("right_hand", 21)):
            result[part + "_pts"] = np.ones((3, count, 3), np.float32).tolist()
            result[part + "_conf"] = np.ones((3, count), np.float32).tolist()
        for frame in result["pose_pts"]:
            frame[11][0] = 0.4
            frame[12][0] = 0.6
        return result
    front = "train/front.mp4"
    shard = tmp_path / "synthetic.parquet"
    pq.write_table(pa.Table.from_pylist([row(front, "front", 7),
                                        row("train/left.mp4", "left", 7)]), shard)
    whitelist = {front: {"view": "front", "ID_sentence": "1", "ID_video": "7",
                         "scene": "lab", "group": "group1", "Sign_sentence": "TÔI",
                         "split": "train"}}
    out = tmp_path / "processed"
    first = process_shard(shard, whitelist, out)
    second = process_shard(shard, whitelist, out)
    assert first["status"] == "complete" and first["samples"] == 1
    assert second["status"] == "resumed_complete"
    path = out / "shards/synthetic.float32.npy"
    compact = np.load(path, mmap_mode="r")
    assert compact.shape == (3, 137, 4)
    assert materialize_features(compact).shape == (3, 137, 7)
    del compact
    manifest = json.loads((out / "shards/synthetic.float32.manifest.json").read_text())
    assert len(manifest["samples"]) == 1 and manifest["samples"][0]["view"] == "front"
    measured = benchmark(out / "shards/synthetic.float32.manifest.json",
                         tmp_path / "benchmark_temp", max_frames=4)
    assert measured["benchmark_frames"] == 3
    assert measured["storage_decision"] == "float32"
    assert measured["test_tensors_used"] is False
    assert not list((tmp_path / "benchmark_temp").iterdir())
    cpu = benchmark_cpu(out)
    assert cpu["loader_samples_measured"] == 1
    assert cpu["temporal_feasibility_read_only"]["2"]["ctc_infeasible"] == 0
    assert cpu["temporal_contract_changed"] is False
    vocab = tmp_path / "vocabulary.json"
    vocab.write_text(json.dumps({"blank_id": 0, "gloss_to_id": {"TÔI": 1}}), encoding="utf-8")
    dataset = CompactDataset(out, "train", vocab)
    item = dataset[0]
    assert item["features"].shape == (3, 137, 7) and item["ids"] == [1]
    qc = validate(out, expected_counts={"train": 1, "validation": 0})
    assert qc["samples"]["train"] == 1 and qc["test_tensors_used"] is False
    assert qc["ctc_infeasible_keys"] == [] and qc["all_landmarks_missing_keys"] == []
    assert qc["landmark_quality_compact_only"]["left_hand"]["missing_fraction"] == 0
    manifest_path = out / "shards/synthetic.float32.manifest.json"
    invalid = {**manifest, "samples": [{**manifest["samples"][0], "glosses": ["TÔI"]*3}]}
    manifest_path.write_text(json.dumps(invalid), encoding="utf-8")
    assert validate(out)["ctc_infeasible_keys"] == [front]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert validate(out, source_inventory={shard.name: manifest["source_sha256"]})["frames"] == 3
    skip = out / "shards/other.skip.json"
    skip.write_text(json.dumps({"source_shard": "other.parquet", "source_revision": REVISION,
                                "source_sha256": "pinned", "source_sha_status": "pinned_inventory_not_downloaded",
                                "selected_keys": 0, "rows_key_column": 2, "test_tensors_used": False}))
    coverage = validate(out, expected_counts={"train": 1, "validation": 0},
                        source_inventory={shard.name: manifest["source_sha256"],
                                          "other.parquet": "pinned"})
    assert coverage["metadata_only_skipped_shards"] == 1
    skip.unlink()
    with pytest.raises(ValueError, match="source shard checksum"):
        validate(out, source_inventory={shard.name: "wrong"})
    with pytest.raises(ValueError, match="test locked"):
        CompactDataset(out, "test", vocab)

    # Simulate interruption after the NPY is complete but while the final
    # manifest/journal tail is being written. Resume must verify and finish.
    manifest_path = out / "shards/synthetic.float32.manifest.json"
    manifest_path.unlink()
    # A real interruption can leave a fully journaled writing NPY before
    # its atomic rename. Windows must release every resumed verification
    # view, otherwise that rename fails with WinError32.
    path.rename(out / "shards/synthetic.float32.writing.npy")
    progress = out / "shards/synthetic.float32.progress.jsonl"
    with progress.open("ab") as handle:
        handle.write(b'{"key": "unfinished')
    resumed = process_shard(shard, whitelist, out)
    assert resumed["status"] == "complete" and resumed["written_this_run"] == 0
    assert progress.read_bytes().endswith(b"\n")
    assert validate(out, expected_counts={"train": 1, "validation": 0})["frames"] == 3
