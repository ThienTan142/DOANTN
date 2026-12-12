"""Bounded train-only GPU AMP/accumulation/checkpoint integration smoke.

Uses fresh disposable weights, exactly one successful optimizer update per
model, and at most16 AMP calibration attempts. No official checkpoint, model
selection, validation or test inference is performed.
"""
from __future__ import annotations

import argparse
import gc
import json
import tempfile
import time
import subprocess
import sys
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml

from scripts.download_dataset import require_rights
from scripts.download_dataset import sha
from scripts.train import seed_all
from src.data.dataset import CompactDataset
from src.data.label_integrity import require_encoding_integrity
from src.data.processed import collate
from src.models import build_model
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.training.epoch_engine import train_epoch

ROOT = Path(__file__).resolve().parents[1]


class SelectedTrain:
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
        self.records = [dataset.records[i] for i in indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.dataset[self.indices[i]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rights-record", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, default=Path("storage/processed"))
    parser.add_argument("--temp-root", type=Path, default=Path("storage/temporary"))
    parser.add_argument("--variant", choices=("model1", "model2", "model3"))
    args = parser.parse_args()
    require_rights(args.rights_record)
    require_encoding_integrity(ROOT)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    config = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    settings = config["training"]
    dataset = CompactDataset(args.storage_root, "train", ROOT / "data/vocabulary.json")
    ranked = sorted(range(len(dataset)), key=lambda i: (dataset.records[i]["frames"], dataset.records[i]["key"]))
    # Fixed16 clips across the available train length distribution (up to95th
    # percentile); do not truncate any selected source sequence.
    indices = [ranked[int(position)] for position in np.linspace(0, (len(ranked)-1)*0.95, 16)]
    fixture = ROOT / "reports/gpu_smoke_fixture.json"
    if fixture.exists():
        fixed = json.loads(fixture.read_text(encoding="utf-8"))
        by_key = {r["key"]: i for i, r in enumerate(dataset.records)}
        indices = [by_key[key] for key in fixed["keys"]]
    else:
        fixture.write_text(json.dumps({"keys": [dataset.records[i]["key"] for i in indices]}, indent=2),
                           encoding="utf-8")
    selected = SelectedTrain(dataset, indices)
    id_to_gloss = {value: key for key, value in dataset.gloss_to_id.items()}
    result = {"scope": "partial_train_only_disposable_gpu_smoke", "torch": torch.__version__,
              "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
              "samples": [{"key": r["key"], "frames": r["frames"]} for r in selected.records],
              "effective_batch_size": 16, "amp": "FP16_model_FP32_CTC", "test_used": False,
              "official_checkpoint_saved": False, "models": [],
              "fixture_sha256": sha(fixture),
              "training_config_sha256": sha(ROOT / "configs/base.yaml"),
              "vocabulary_sha256": sha(ROOT / "data/vocabulary.json"),
              "model_source_sha256": sha(ROOT / "src/models/architectures.py"),
              "epoch_engine_sha256": sha(ROOT / "src/training/epoch_engine.py")}
    if args.variant is None:
        # CUDA/cuDNN host allocations may remain cached across model instances.
        # Fresh children isolate those allocations and reuse completed reports.
        for variant in config["model_variants"]:
            output = ROOT / f"reports/gpu_smoke_{variant}.json"
            reused = False
            if output.is_file():
                old = json.loads(output.read_text(encoding="utf-8"))
                reused = all(old.get(k) == result[k] for k in
                             ("torch", "fixture_sha256", "model_source_sha256", "epoch_engine_sha256",
                              "training_config_sha256", "vocabulary_sha256"))
            if not reused:
                subprocess.run([sys.executable, "-m", "scripts.smoke_gpu_train", "--variant", variant,
                                "--rights-record", str(args.rights_record),
                                "--storage-root", str(args.storage_root), "--temp-root", str(args.temp_root)],
                               cwd=ROOT, check=True)
            old = json.loads(output.read_text(encoding="utf-8"))
            result["models"].extend(old["models"])
        (ROOT / "reports/gpu_train_smoke.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
        print(json.dumps(result, ensure_ascii=True))
        return
    torch.set_num_threads(2)
    for variant in (args.variant,):
        if psutil.virtual_memory().available < 1500*2**20:
            raise MemoryError("RAM floor: need1500MiB before GPU model smoke")
        seed_all(config["seed"])
        model = build_model(variant, len(id_to_gloss), settings["dropout"]).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                      weight_decay=settings["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["max_epochs"])
        scaler = torch.amp.GradScaler("cuda")
        before = model.head.bias.detach().clone()
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        progress = None
        for attempt in range(16):
            progress = train_epoch(model, optimizer, scaler, selected, epoch=attempt, seed=config["seed"],
                                   settings=settings, device=torch.device("cuda"), id_to_gloss=id_to_gloss,
                                   use_amp=True, progress=progress, checkpoint_interval=1)
            if progress["global_update"]:
                break
        if progress["global_update"] != 1:
            raise ValueError("AMP smoke failed to produce exactly one successful update")
        delta = float((model.head.bias.detach()-before).abs().max())
        if not delta > 0:
            raise ValueError("optimizer did not change head weights")
        args.temp_root.mkdir(parents=True, exist_ok=True)
        identity = {"scope": "disposable_smoke", "variant": variant, "torch": torch.__version__}
        with tempfile.TemporaryDirectory(prefix="doantn_gpu_smoke_", dir=args.temp_root) as temporary:
            path = Path(temporary) / "boundary.pt"
            save_checkpoint(path, model, optimizer, scheduler, epoch=attempt, best_wer=float("inf"),
                            identity=identity, config=config, scaler=scaler, training_progress=progress)
            expected_rng = torch.rand(3, device="cuda")
            restored = build_model(variant, len(id_to_gloss), settings["dropout"]).cuda()
            opt2 = torch.optim.AdamW(restored.parameters(), lr=settings["learning_rate"])
            scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=settings["max_epochs"])
            scaler2 = torch.amp.GradScaler("cuda")
            payload = load_checkpoint(path, restored, opt2, scheduler2, identity, scaler=scaler2)
            if not torch.equal(expected_rng, torch.rand(3, device="cuda")):
                raise ValueError("CUDA RNG checkpoint restore failed")
            if any(not torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters())):
                raise ValueError("GPU model checkpoint restore mismatch")
            for original_param, restored_param in zip(model.parameters(), restored.parameters()):
                for key, value in optimizer.state[original_param].items():
                    actual = opt2.state[restored_param][key]
                    if isinstance(value, torch.Tensor) and not torch.equal(value.to(actual.device), actual):
                        raise ValueError("GPU optimizer state restore mismatch")
            if scheduler.state_dict() != scheduler2.state_dict():
                raise ValueError("GPU scheduler state restore mismatch")
            if payload["training_progress"] != progress or scaler2.state_dict() != scaler.state_dict():
                raise ValueError("sampler/scaler checkpoint restore mismatch")
            model.eval()
            restored.eval()
            batch = collate([selected[0]])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                a, _ = model(batch["x"].cuda(), batch["lengths"])
                b, _ = restored(batch["x"].cuda(), batch["lengths"])
            error = float((a-b).abs().max())
            if not torch.isfinite(a).all() or error != 0:
                raise ValueError("checkpoint reload inference differs")
            del restored, opt2, scheduler2, scaler2, batch, a, b, payload
        result["models"].append({"variant": variant, "optimizer_updates": 1,
                                 "amp_calibration_attempts": progress["optimizer_attempts"],
                                 "amp_skipped": progress["amp_skipped"], "final_amp_scale": scaler.get_scale(),
                                 "head_bias_max_delta": delta, "reload_max_logit_error": error,
                                 "sampler_rng_optimizer_scaler_restore": "PASS",
                                 "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
                                 "seconds": time.perf_counter()-started,
                                 "micro_batch": progress["micro_batch"]})
        del model, optimizer, scheduler, scaler, before
        gc.collect()
        torch.cuda.empty_cache()
    target = ROOT / f"reports/gpu_smoke_{args.variant}.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
