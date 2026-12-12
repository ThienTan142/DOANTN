"""Read-only compact shard integrity audit, train/validation only by default."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.download_dataset import REVISION, require_rights, sha

ROOT = Path(__file__).resolve().parents[1]


def validate(root: Path, *, expected_counts: dict[str, int] | None = None,
             source_inventory: dict[str, str] | None = None) -> dict:
    manifests = sorted((root / "shards").glob("*.manifest.json"))
    if not manifests:
        raise ValueError("no compact manifests")
    keys = set()
    counts = Counter()
    frame_count = 0
    fps_values = []
    dtype_counts = Counter()
    covered_sources = set()
    quality = {name: {"observed": 0, "total": 0} for name in ("left_hand", "right_hand", "body", "face")}
    ctc_invalid = []
    all_missing = []
    lengths = []
    frames_per_token = []
    for path in manifests:
        info = json.loads(path.read_text(encoding="utf-8"))
        if info["source_shard"] in covered_sources:
            raise ValueError(f"duplicate source shard: {path}")
        covered_sources.add(info["source_shard"])
        if info["source_revision"] != REVISION:
            raise ValueError(f"source revision mismatch: {path}")
        if info["mapping_sha256"] != sha(ROOT / "configs/keypoints.yaml"):
            raise ValueError(f"mapping mismatch: {path}")
        if source_inventory is not None and source_inventory.get(info["source_shard"]) != info["source_sha256"]:
            raise ValueError(f"source shard checksum differs from pinned inventory: {path}")
        samples = info["samples"]
        if not samples:
            if info["total_frames"] != 0:
                raise ValueError("empty manifest with frames")
            continue
        npy = path.with_name(path.name.replace(".manifest.json", ".npy"))
        if not npy.exists() or sha(npy) != info["npy_sha256"]:
            raise IOError(f"processed NPY checksum mismatch: {npy}")
        data = np.load(npy, mmap_mode="r", allow_pickle=False)
        if data.shape != (info["total_frames"], 137, 4) or str(data.dtype) != info["dtype"]:
            raise ValueError(f"processed NPY shape/dtype mismatch: {npy}")
        intervals = []
        for item in samples:
            key = item["key"]
            if key in keys:
                raise ValueError(f"duplicate sample key: {key}")
            keys.add(key)
            split = item["split"]
            if split not in ("train", "validation"):
                raise PermissionError("test tensor encountered before final freeze")
            start, frames = item["frame_offset"], item["frames"]
            if start < 0 or frames < 1 or start + frames > len(data):
                raise ValueError(f"invalid frame interval: {key}")
            view = data[start:start+frames]
            if not np.isfinite(view).all() or not ((view[:, :, 3] >= 0) & (view[:, :, 3] <= 1)).all():
                raise ValueError(f"invalid compact values: {key}")
            if hashlib.sha256(view.tobytes(order="C")).hexdigest() != info["sample_sha256"][key]:
                raise IOError(f"sample checksum mismatch: {key}")
            if item["view"] != "front":
                raise ValueError(f"non-Front sample: {key}")
            tokens = item["glosses"]
            repeated = sum(a == b for a, b in zip(tokens, tokens[1:]))
            if not tokens or frames < len(tokens)+repeated:
                ctc_invalid.append(key)
            observed = view[:, :, 3] > 0
            if not observed.any():
                all_missing.append(key)
            for name, (begin, end) in zip(quality, ((0, 21), (21, 42), (42, 55), (55, 137))):
                quality[name]["observed"] += int(observed[:, begin:end].sum())
                quality[name]["total"] += frames*(end-begin)
            lengths.append(frames)
            if tokens:
                frames_per_token.append(frames/len(tokens))
            intervals.append((start, start + frames))
            counts[split] += 1
            dtype_counts[info["dtype"]] += 1
            frame_count += frames
            fps_values.append(item["fps"])
        intervals.sort()
        if intervals[0][0] != 0 or intervals[-1][1] != len(data) or any(a[1] != b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError(f"gaps/overlaps in compact shard: {npy}")
    skips = sorted((root / "shards").glob("*.skip.json"))
    for path in skips:
        record = json.loads(path.read_text(encoding="utf-8"))
        source = record.get("source_shard")
        if (source in covered_sources or record.get("source_revision") != REVISION or
            record.get("source_sha_status") != "pinned_inventory_not_downloaded" or
            record.get("selected_keys") != 0 or record.get("rows_key_column", 0) < 1 or
            record.get("test_tensors_used") is not False or
            source_inventory is not None and source_inventory.get(source) != record.get("source_sha256")):
            raise ValueError(f"invalid metadata-only skip record: {path}")
        covered_sources.add(source)
    if expected_counts:
        for split in ("train", "validation"):
            if counts[split] != expected_counts[split]:
                raise ValueError(f"incomplete {split}: {counts[split]}/{expected_counts[split]}")
        if source_inventory is not None and covered_sources != set(source_inventory):
            raise ValueError("source inventory not fully covered by manifests/key-only skips")
    return {"scope": "train_validation_only", "shards": len(manifests),
            "metadata_only_skipped_shards": len(skips),
            "source_coverage_shards": len(covered_sources),
            "samples": dict(counts), "frames": frame_count,
            "storage_dtype_samples": dict(dtype_counts),
            "fps_min": min(fps_values) if fps_values else None,
            "fps_max": max(fps_values) if fps_values else None,
            "ctc_infeasible_keys": ctc_invalid, "all_landmarks_missing_keys": all_missing,
            "landmark_quality_compact_only": {name: {**value,
                "missing_fraction": 1-value["observed"]/value["total"] if value["total"] else None}
                for name, value in quality.items()},
            "frame_length_quantiles": np.quantile(lengths, [0, .5, .9, .95, .99, 1]).tolist() if lengths else [],
            "median_frames_per_gloss": float(np.median(frames_per_token)) if frames_per_token else None,
            "test_tensors_used": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path,
                        default=Path(os.environ.get("DOANTN_STORAGE_ROOT", ROOT / "data/processed")))
    parser.add_argument("--rights-record", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true", help="one-shard pilot only")
    args = parser.parse_args()
    require_rights(args.rights_record)
    expected = (None if args.allow_partial else
                json.loads((ROOT / "data/splits/split_report.json").read_text(encoding="utf-8"))["split_rows"])
    inventory = json.loads((ROOT / "configs/shard_inventory.json").read_text(encoding="utf-8"))
    pinned = {Path(item["path"]).name: item["sha256"] for item in inventory["shards"]}
    result = validate(args.root, expected_counts=expected, source_inventory=pinned)
    target = ROOT / "reports/compact_validation.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if result["ctc_infeasible_keys"]:
        raise ValueError("CTC-infeasible compact samples; report saved, no samples dropped")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
