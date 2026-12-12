"""Measured synthetic storage pilot; never reads TriViS keypoint tensors."""
from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from src.data.compact import materialize_features

ROOT = Path(__file__).resolve().parents[1]


class PeakRSS:
    """Sample process RSS during a short benchmark operation."""
    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(0.001):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.worker.join()


def make_synthetic(seed: int = 42) -> tuple[np.ndarray, list[tuple[int, int]]]:
    rng = np.random.default_rng(seed)
    samples = []
    offsets = []
    cursor = 0
    for i in range(32):
        t = 80 + (i * 17) % 90
        sequence = np.empty((t, 137, 4), dtype=np.float32)
        baseline = rng.uniform(0.25, 0.75, (137, 3)).astype(np.float32)
        motion = rng.normal(0, 0.002, (t, 137, 3)).astype(np.float32).cumsum(axis=0)
        sequence[:, :, :3] = baseline[None] + motion
        sequence[:, :, 3] = rng.uniform(0.6, 1, (t, 137))
        sequence[:, 43, 0] = 0.4
        sequence[:, 44, 0] = 0.6
        sequence[:, 43:45, 1] = 0.45
        sequence[::11, 0:21] = 0  # missing left hand
        if i % 5 == 0:
            sequence[::7, 55:137] = 0  # missing face
        samples.append(sequence)
        offsets.append((cursor, t))
        cursor += t
    return np.concatenate(samples), offsets


def benchmark(out: Path) -> list[dict]:
    if psutil.virtual_memory().available < 1200 * 2**20:
        raise MemoryError("synthetic DataLoader benchmark needs 1200 MiB available RAM before torch import")
    import torch
    from torch.utils.data import DataLoader, Dataset

    out.mkdir(parents=True, exist_ok=True)
    source, offsets = make_synthetic()
    reference = [materialize_features(source[o:o+t]) for o, t in offsets]
    cases = (("fp32_npy", np.float32, False), ("fp16_npy", np.float16, False),
             ("fp16_npz", np.float16, True))
    rows = []
    for name, dtype, compressed in cases:
        path = out / (name + (".npz" if compressed else ".npy"))
        with PeakRSS() as peak:
            start = time.perf_counter()
            if compressed:
                np.savez_compressed(path, frames=source.astype(dtype))
            else:
                array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=source.shape)
                array[:] = source
                array.flush()
                del array
            convert_sec = time.perf_counter() - start
            start = time.perf_counter()
            if compressed:
                with np.load(path, allow_pickle=False) as archive:
                    loaded = archive["frames"]
            else:
                loaded = np.load(path, mmap_mode="r", allow_pickle=False)
            features = [materialize_features(loaded[o:o+t]) for o, t in offsets]
            read_sec = time.perf_counter() - start
            class Replay(Dataset):
                def __len__(self):
                    return len(offsets)

                def __getitem__(self, index):
                    offset, length = offsets[index]
                    return torch.from_numpy(materialize_features(loaded[offset:offset+length]))

            loader = DataLoader(Replay(), batch_size=2, num_workers=0,
                                pin_memory=False, collate_fn=lambda items: items)
            start = time.perf_counter()
            for _ in range(5):
                for batch in loader:
                    assert batch[0].shape[1:] == (137, 7)
            loader_sec = time.perf_counter() - start
        diffs = [np.abs(a - b) for a, b in zip(features, reference)]
        mask_equal = all(np.array_equal(a[:, :, 3] > 0, b[:, :, 3] > 0)
                         for a, b in zip(features, reference))
        row = {"scope": "synthetic_only", "format": name, "samples": len(offsets),
               "frames": int(len(source)), "bytes": path.stat().st_size,
               "ratio_vs_fp32_npy": None, "write_seconds": round(convert_sec, 4),
               "read_materialize_seconds": round(read_sec, 4),
               "frames_per_second": round(len(source) / read_sec, 1),
               "dataloader_seconds_5_passes": round(loader_sec, 4),
               "dataloader_frames_per_second": round(5 * len(source) / loader_sec, 1),
               "sampled_peak_rss_mib": round(peak.peak / 2**20, 1),
               "max_abs_confidence": float(np.max(np.abs(source[:, :, 3] -
                                                        loaded[:, :, 3].astype(np.float32)))),
               "max_abs_all_7": float(max(d.max() for d in diffs)),
               "max_abs_normalized_xyz": float(max(d[:, :, :3].max() for d in diffs)),
               "max_abs_velocity": float(max(d[:, :, 4:].max() for d in diffs)),
               "mask_equal": mask_equal}
        rows.append(row)
    baseline_size = rows[0]["bytes"]
    for row in rows:
        row["ratio_vs_fp32_npy"] = round(row["bytes"] / baseline_size, 4)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/compression_synthetic")
    args = parser.parse_args()
    rows = benchmark(args.output_dir)
    report = ROOT / "reports"
    report.mkdir(exist_ok=True)
    with (report / "storage_benchmark.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = ["# Synthetic storage benchmark", "", "Không sử dụng TriViS tensors. Tất cả số đo bên dưới chỉ là synthetic; không suy diễn accuracy/WER thật.", "",
               "| Format | Bytes | Ratio vs FP32 NPY | Write s | Read+materialize s | DataLoader frames/s | Peak RSS MiB | Max confidence error | Max XYZ error | Max velocity error | Mask equal |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        summary.append(f"| {row['format']} | {row['bytes']:,} | {row['ratio_vs_fp32_npy']:.4f} | {row['write_seconds']:.4f} | {row['read_materialize_seconds']:.4f} | {row['dataloader_frames_per_second']:,.0f} | {row['sampled_peak_rss_mib']:.1f} | {row['max_abs_confidence']:.6g} | {row['max_abs_normalized_xyz']:.6g} | {row['max_abs_velocity']:.6g} | {row['mask_equal']} |")
    # Float16 can erase very small positive confidence; dataset must be audited.
    tiny = np.float32(1e-8)
    edge_mask_preserved = bool(np.float16(tiny) > 0)
    summary += ["", f"Stress test confidence=1e-8: FP16 retains positive mask = {edge_mask_preserved}.",
                "Peak RSS được lấy mẫu mỗi 1 ms, có thể bỏ sót đỉnh ngắn hơn 1 ms. DataLoader throughput (CSV) là 5 lượt, batch2, num_workers0, chưa có model hoặc GPU.",
                "Float16 chỉ là candidate. Cần khảo sát confidence thật và validation parity trước khi chọn."]
    (report / "storage_benchmark.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    estimate = {"source_real_frames_verified": False, "front_samples_metadata": 28151,
                "real_total_frames": None, "estimated_total_bytes": None,
                "bytes_per_frame_fp32_137x4": 137 * 4 * 4,
                "bytes_per_frame_fp16_137x4": 137 * 4 * 2,
                "synthetic_benchmark_rows": rows,
                "warning": "Do not scale 90.58 GiB by element count; source Parquet compression and frame totals are unknown."}
    (report / "storage_estimation.json").write_text(json.dumps(estimate, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    print(json.dumps({"synthetic_frames": rows[0]["frames"],
                      "bytes": {r["format"]: r["bytes"] for r in rows},
                      "float16_tiny_confidence_mask_preserved": edge_mask_preserved}))


if __name__ == "__main__":
    main()
