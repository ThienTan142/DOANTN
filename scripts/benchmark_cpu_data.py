"""Small train-only CPU loader benchmark and read-only temporal feasibility.

Optional one-update CPU model smoke is diagnostic only: fresh disposable
weights, one full train sample, no checkpoint/model selection or main training.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import psutil

from scripts.benchmark_storage import PeakRSS
from scripts.download_dataset import require_rights
from src.data.compact import materialize_features
from src.data.label_integrity import require_encoding_integrity

ROOT = Path(__file__).resolve().parents[1]


def guard(minimum=512):
    available = psutil.virtual_memory().available/2**20
    if available < minimum:
        raise MemoryError(f"RAM floor: need {minimum} MiB; available {available:.1f} MiB")


def benchmark(storage: Path, *, smoke_models: bool = False) -> dict:
    guard(768)
    samples = []
    for path in sorted((storage / "shards").glob("*.manifest.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        data = path.with_name(path.name.replace(".manifest.json", ".npy"))
        samples.extend({**item, "data": data, "sha256": info["sample_sha256"][item["key"]]}
                       for item in info["samples"] if item["split"] == "train")
    if not samples:
        raise ValueError("no train samples")
    samples.sort(key=lambda x: (x["frames"], x["key"]))
    temporal = {}
    lengths = np.array([s["frames"] for s in samples])
    targets = np.array([len(s["glosses"]) for s in samples])
    repeats = np.array([sum(a == b for a, b in zip(s["glosses"], s["glosses"][1:])) for s in samples])
    for stride in (1, 2, 4):
        output = (lengths + stride-1)//stride
        temporal[str(stride)] = {"hypothetical_stride": stride,
                                "ctc_infeasible": int(np.count_nonzero(output < targets+repeats)),
                                "median_frames_per_token": float(np.median(output/targets))}
    times = []
    first = None
    import hashlib
    with PeakRSS() as peak:
        for sample in samples[:8]:
            guard()
            started = time.perf_counter()
            mm = np.load(sample["data"], mmap_mode="r", allow_pickle=False)
            raw = mm[sample["frame_offset"]:sample["frame_offset"]+sample["frames"]]
            if hashlib.sha256(raw.tobytes()).hexdigest() != sample["sha256"]:
                raise IOError("train slice checksum mismatch")
            features = materialize_features(raw)
            if first is None:
                first = features.copy()
            times.append(time.perf_counter()-started)
            del features, raw, mm
    result = {"scope": "partial_compact_train_only", "train_samples_available": len(samples),
              "loader_samples_measured": len(times), "loader_seconds": times,
              "loader_mean_seconds": sum(times)/len(times),
              "sampled_peak_rss_mib": peak.peak/2**20,
              "num_workers": 0, "cpu_cache": "one sample; no persistent array cache",
              "temporal_feasibility_read_only": temporal, "temporal_contract_changed": False,
              "test_tensors_used": False, "models": {}}
    if smoke_models:
        try:
            guard(1500)
        except MemoryError as error:
            result["model_smoke_status"] = "RESOURCE_BLOCKED"
            result["model_smoke_reason"] = str(error)
            return result
        import torch
        from src.models.architectures import build_model
        from src.losses.ctc import ctc_loss
        vocab = json.loads((ROOT / "data/vocabulary.json").read_text(encoding="utf-8"))["gloss_to_id"]
        for name in ("model1", "model2", "model3"):
            guard()
            torch.manual_seed(42)
            torch.set_num_threads(2)
            model = build_model(name, len(vocab)).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
            x = torch.from_numpy(first[None])
            length = torch.tensor([first.shape[0]])
            ids = torch.tensor([vocab[g] for g in samples[0]["glosses"]])
            started = time.perf_counter()
            logits, outlength = model(x, length)
            guard()
            loss = ctc_loss(logits.float(), ids, outlength, torch.tensor([len(ids)]))
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(loss) or not torch.isfinite(gradient):
                raise ValueError("nonfinite CPU smoke loss/gradient")
            guard()
            optimizer.step()
            result["models"][name] = {"updates": 1, "train_sample_key": samples[0]["key"],
                                       "full_frames": len(first), "ctc_loss": float(loss.detach()),
                                       "gradient_norm_before_clip": float(gradient),
                                       "seconds": time.perf_counter()-started,
                                       "precision": "FP32", "checkpoint_saved": False}
            del optimizer, model, x, ids, logits, loss, gradient
            gc.collect()
        result["model_smoke_status"] = "PASS_DISPOSABLE_ONE_UPDATE_ONLY"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-root", type=Path, default=Path("storage/processed"))
    parser.add_argument("--rights-record", type=Path, required=True)
    parser.add_argument("--smoke-models", action="store_true")
    args = parser.parse_args()
    require_rights(args.rights_record)
    require_encoding_integrity(ROOT)
    result = benchmark(args.storage_root, smoke_models=args.smoke_models)
    (ROOT / "reports/cpu_data_benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
