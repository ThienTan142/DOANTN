"""Bounded train-only pilot of compact FP32 versus FP16 storage.

Requires a rights record. Reads only train entries from one verified compact
manifest; never opens validation/test tensor slices for format selection.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.benchmark_storage import PeakRSS
from scripts.download_dataset import require_rights, sha
from src.data.compact import materialize_features

ROOT = Path(__file__).resolve().parents[1]


def benchmark(manifest_path: Path, temp_root: Path, max_frames: int = 2048) -> dict:
    info = json.loads(manifest_path.read_text(encoding="utf-8"))
    if info["dtype"] != "float32":
        raise ValueError("real pilot needs a verified FP32 source")
    data_path = manifest_path.with_name(manifest_path.name.replace(".manifest.json", ".npy"))
    if sha(data_path) != info["npy_sha256"]:
        raise IOError("pilot compact source checksum mismatch")
    data = np.load(data_path, mmap_mode="r", allow_pickle=False)
    train = [item for item in info["samples"] if item["split"] == "train"]
    if not train or any(item["split"] not in ("train", "validation") for item in info["samples"]):
        raise ValueError("pilot has no train sample or contains reserved test")
    selected = []
    frames = 0
    min_positive_conf = float("inf")
    mask_changes_all = 0
    missing = 0
    total_points = 0
    invalid_ctc = 0
    for item in train:
        start = item["frame_offset"]
        raw = data[start:start + item["frames"]]
        if raw.shape != (item["frames"], 137, 4) or not np.isfinite(raw).all():
            raise ValueError(f"invalid train compact tensor: {item['key']}")
        conf = raw[:, :, 3]
        positive = conf[conf > 0]
        if positive.size:
            min_positive_conf = min(min_positive_conf, float(positive.min()))
        mask_changes_all += int(np.count_nonzero((conf > 0) != (conf.astype(np.float16) > 0)))
        missing += int(np.count_nonzero(conf == 0))
        total_points += int(conf.size)
        labels = item["glosses"]
        repeats = sum(a == b for a, b in zip(labels, labels[1:]))
        invalid_ctc += int(item["frames"] < len(labels) + repeats)
        if frames + len(raw) <= max_frames:
            selected.append(item)
            frames += len(raw)
    if not selected:
        raise ValueError("no train sample fits bounded benchmark frame budget")
    if mask_changes_all:
        fp16_decision = "REJECT_MASK_LOSS"
    else:
        fp16_decision = "DEFER_VALIDATION_PARITY"
    temp_root.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(prefix="doantn_real_pilot_", dir=temp_root) as temporary:
        folder = Path(temporary)
        offsets = []
        cursor = 0
        for item in selected:
            offsets.append((item["frame_offset"], item["frames"], cursor))
            cursor += item["frames"]
        fp32 = np.lib.format.open_memmap(folder / "fp32.npy", mode="w+", dtype="float32",
                                         shape=(frames, 137, 4))
        for source, length, dest in offsets:
            fp32[dest:dest + length] = data[source:source + length]
        fp32.flush()
        reference = [materialize_features(fp32[dest:dest + length])
                     for _, length, dest in offsets]
        for name, dtype, archive in (("fp32_npy", np.float32, False),
                                     ("fp16_npy", np.float16, False),
                                     ("fp16_npz", np.float16, True)):
            path = folder / (name + (".npz" if archive else ".npy"))
            with PeakRSS() as peak:
                start_time = time.perf_counter()
                if archive:
                    np.savez_compressed(path, frames=fp32.astype(dtype))
                elif name != "fp32_npy":
                    out = np.lib.format.open_memmap(path, mode="w+", dtype=dtype,
                                                    shape=fp32.shape)
                    out[:] = fp32
                    out.flush()
                    del out
                else:
                    path = folder / "fp32.npy"
                conversion_seconds = time.perf_counter() - start_time
                start_time = time.perf_counter()
                if archive:
                    with np.load(path, allow_pickle=False) as handle:
                        loaded = handle["frames"]
                else:
                    loaded = np.load(path, mmap_mode="r", allow_pickle=False)
                compared = [materialize_features(loaded[dest:dest + length])
                            for _, length, dest in offsets]
                read_seconds = time.perf_counter() - start_time
                xyz_error = max(float(np.max(np.abs(a[:, :, :3] - b[:, :, :3])))
                                for a, b in zip(reference, compared))
                velocity_error = max(float(np.max(np.abs(a[:, :, 4:] - b[:, :, 4:])))
                                     for a, b in zip(reference, compared))
                confidence_error = max(float(np.max(np.abs(fp32[dest:dest + length, :, 3] -
                                                       loaded[dest:dest + length, :, 3].astype(np.float32))))
                                       for _, length, dest in offsets)
                mask_changes = sum(int(np.count_nonzero((fp32[dest:dest + length, :, 3] > 0) !=
                                                        (loaded[dest:dest + length, :, 3] > 0)))
                                   for _, length, dest in offsets)
            rows.append({"format": name, "samples": len(selected), "frames": frames,
                         "bytes": path.stat().st_size,
                         "conversion_seconds": round(conversion_seconds, 4),
                         "read_materialize_seconds": round(read_seconds, 4),
                         "frames_per_second": round(frames / read_seconds, 1),
                         "sampled_peak_rss_mib": round(peak.peak / 2**20, 1),
                         "max_abs_xyz_error": xyz_error,
                         "max_abs_velocity_error": velocity_error,
                         "max_abs_confidence_error": confidence_error,
                         "mask_changes": mask_changes})
            del loaded, compared
        baseline = rows[0]["bytes"]
        for row in rows:
            row["ratio_vs_fp32_npy"] = round(row["bytes"] / baseline, 4)
        # Windows keeps a memory-mapped NPY open until its final Python
        # reference is released; TemporaryDirectory cannot remove it sooner.
        del fp32, reference
    return {"scope": "train_only_real_pilot", "source_manifest": str(manifest_path),
            "source_manifest_sha256": sha(manifest_path), "train_samples_scanned": len(train),
            "train_frames_scanned": sum(item["frames"] for item in train),
            "benchmark_samples": len(selected), "benchmark_frames": frames,
            "missing_landmark_fraction": missing / total_points,
            "minimum_positive_confidence": (min_positive_conf if np.isfinite(min_positive_conf) else None),
            "fp16_mask_changes_all_train": mask_changes_all,
            "ctc_infeasible_train_samples": invalid_ctc, "storage_decision": "float32",
            "fp16_candidate_status": fp16_decision,
            "decision_reason": "Keep FP32 until model/validation parity is measured; no checkpoint exists yet.",
            "rows": rows, "test_tensors_used": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--rights-record", type=Path, required=True)
    parser.add_argument("--temp-root", type=Path,
                        default=Path(os.environ.get("DOANTN_TEMP_ROOT", "storage/tmp")))
    parser.add_argument("--max-frames", type=int, default=2048)
    args = parser.parse_args()
    require_rights(args.rights_record)
    result = benchmark(args.manifest, args.temp_root, args.max_frames)
    target = ROOT / "reports/real_storage_pilot.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("train_samples_scanned", "benchmark_frames",
                                                    "fp16_mask_changes_all_train", "storage_decision")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
