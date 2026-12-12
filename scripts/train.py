"""Sequential compact-shard CSLR training, gated by rights and full QC."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
import psutil
from torch.utils.data import DataLoader

from scripts.download_dataset import require_rights
from src.data.processed import collate, file_sha
from src.data.dataset import CompactDataset, manifest_fingerprint
from src.decoding.greedy_decoder import greedy_decode
from src.losses.ctc import ctc_loss
from src.metrics.wer import corpus_wer
from src.data.label_integrity import require_encoding_integrity
from src.models import build_model
from src.training.checkpoint import save_checkpoint, load_checkpoint, checkpoint_present
from src.training.epoch_engine import train_epoch
from src.training.preflight import require_gpu_smoke
from src.training.budget import load_epoch_limit

ROOT = Path(__file__).resolve().parents[1]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device, id_to_gloss, use_amp: bool = False) -> dict:
    model.eval()
    pairs = []
    loss_sum, loss_count, oov_count = 0.0, 0, 0
    with torch.inference_mode():
        for batch in loader:
            if psutil.virtual_memory().available < 512*2**20:
                raise MemoryError("RAM floor during validation; resume from completed train checkpoint")
            x, lengths = batch["x"].to(device), batch["lengths"]
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits, _ = model(x, lengths)
            hypotheses = greedy_decode(logits, lengths)
            for i, item in enumerate(batch["items"]):
                predicted = [id_to_gloss[j] for j in hypotheses[i]]
                pairs.append((item["glosses"], predicted))
                if any(v is None for v in item["ids"]):
                    oov_count += 1
                    continue
                targets = torch.tensor(item["ids"], dtype=torch.long, device=device)
                try:
                    loss = ctc_loss(logits[i:i+1, :lengths[i]].float(), targets,
                                    lengths[i:i+1], torch.tensor([len(targets)]))
                except ValueError:
                    continue
                loss_sum += float(loss)
                loss_count += 1
    score = corpus_wer(pairs)
    return {**score, "ctc_loss_valid_only": loss_sum / loss_count if loss_count else None,
            "ctc_loss_count": loss_count, "oov_sentence_count": oov_count,
            "sample_count": len(pairs)}


def run(variant: str, rights_record: Path, resume: bool = False, allow_cpu: bool = False,
        storage_root: Path | None = None) -> None:
    require_rights(rights_record)
    require_encoding_integrity(ROOT)
    if psutil.virtual_memory().available < 1500*2**20:
        raise MemoryError("RAM floor: need1500MiB before training initialization")
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError("PyTorch CUDA unavailable; full training requires GPU or explicit --allow-cpu")
    if torch.cuda.is_available():
        require_gpu_smoke(ROOT, torch.__version__, torch.version.cuda)
    config = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    settings = config["training"]
    epoch_limit = load_epoch_limit(ROOT, settings["max_epochs"])
    print(json.dumps({"model": variant, "max_total_epochs": epoch_limit,
                      "scheduler_horizon_epochs": settings["max_epochs"],
                      "early_stopping_patience": settings["early_stopping_patience"]}), flush=True)
    seed_all(config["seed"])
    vocab_path = ROOT / "data/vocabulary.json"
    split_report = ROOT / "data/splits/split_report.json"
    storage_root = storage_root or Path(os.environ.get("DOANTN_STORAGE_ROOT", ROOT / "data/processed"))
    train = CompactDataset(storage_root, "train", vocab_path)
    validation = CompactDataset(storage_root, "validation", vocab_path)
    expected_counts = json.loads(split_report.read_text(encoding="utf-8"))["split_rows"]
    if len(train) != expected_counts["train"] or len(validation) != expected_counts["validation"]:
        raise ValueError("processed train/validation incomplete; refusing training")
    vocab = train.gloss_to_id
    id_to_gloss = {value: key for key, value in vocab.items()}
    identity = {"variant": variant, "vocabulary_sha256": file_sha(vocab_path),
                "split_report_sha256": file_sha(split_report),
                "compact_manifests_sha256": manifest_fingerprint(storage_root),
                "feature_contract": config["feature_contract"],
                "source_revision": config["dataset_revision"]}
    identity["training_config_sha256"] = file_sha(ROOT / "configs/base.yaml")
    identity["runtime"] = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
                           "cudnn": torch.backends.cudnn.version()}
    identity["epoch_engine_sha256"] = file_sha(ROOT / "src/training/epoch_engine.py")
    identity["checkpoint_io_sha256"] = {
        name: file_sha(ROOT / "src/training" / name)
        for name in ("checkpoint.py", "checkpoint_files.py")}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and settings["precision"] == "amp_fp16_model_ctc_fp32"
    model = build_model(variant, len(vocab), settings["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["max_epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ckpt_dir = ROOT / "checkpoints" / variant
    last, best = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    history = ckpt_dir / "history.csv"
    start_epoch, best_wer, bad_epochs = 0, float("inf"), 0
    progress = None
    if resume:
        state = load_checkpoint(last, model, optimizer, scheduler, identity, scaler=scaler)
        start_epoch, best_wer = state["epoch"], state["best_wer"]
        bad_epochs = state.get("bad_epochs", 0)
        progress = state.get("training_progress")
        if bad_epochs >= settings["early_stopping_patience"] or start_epoch >= epoch_limit:
            print(json.dumps({"model": variant, "status": "already_completed_registered_budget",
                              "epoch": start_epoch, "max_total_epochs": epoch_limit,
                              "best_wer": best_wer}), flush=True)
            return
    elif checkpoint_present(last) or checkpoint_present(best):
        raise FileExistsError("existing run; pass --resume, never overwrite a run from scratch")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not history.exists():
        with history.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(["epoch", "train_loss", "train_wer", "val_wer",
                                         "val_ctc_loss_valid_only", "lr", "seconds", "peak_gpu_mib"])
    for epoch in range(start_epoch, epoch_limit):
        val_loader = DataLoader(validation, batch_size=1, shuffle=False, collate_fn=collate,
                                num_workers=0, pin_memory=False)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        def save_boundary(current):
            save_checkpoint(last, model, optimizer, scheduler, epoch=epoch, best_wer=best_wer,
                            identity=identity, config=config, bad_epochs=bad_epochs, scaler=scaler,
                            training_progress=current)

        result = train_epoch(model, optimizer, scaler, train, epoch=epoch, seed=config["seed"],
                             settings=settings, device=device, id_to_gloss=id_to_gloss,
                             use_amp=use_amp, progress=progress, save_boundary=save_boundary)
        train_score = result["counts"].copy()
        train_score["WER"] = (train_score["S"]+train_score["D"]+train_score["I"])/train_score["N"]
        train_loss_sum = result["loss_sum"]
        tic = time.monotonic()
        if psutil.virtual_memory().available < 768*2**20:
            raise MemoryError("RAM floor before validation; completed train boundary already saved")
        val_score = evaluate(model, val_loader, device, id_to_gloss, use_amp)
        scheduler.step()
        improved = val_score["WER"] < best_wer
        if improved:
            best_wer, bad_epochs = val_score["WER"], 0
        else:
            bad_epochs += 1
        peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
        elapsed = result["seconds"] + time.monotonic() - tic
        with history.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        rows = [rows[0]] + [row for row in rows[1:] if int(row[0]) != epoch+1]
        rows.append([epoch+1, train_loss_sum/len(train), train_score["WER"], val_score["WER"],
                     val_score["ctc_loss_valid_only"], optimizer.param_groups[0]["lr"], elapsed, peak])
        temporary = history.with_suffix(".csv.writing")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, history)
        progress = {"epoch": epoch+1, "next_batch": 0, "global_update": result["global_update"],
                    "optimizer_attempts": result["optimizer_attempts"], "amp_skipped": result["amp_skipped"],
                    "micro_batch": result["micro_batch"], "oom_reductions": result["oom_reductions"]}
        save_checkpoint(last, model, optimizer, scheduler, epoch=epoch+1, best_wer=best_wer,
                        identity=identity, config=config, bad_epochs=bad_epochs, scaler=scaler,
                        training_progress=progress)
        if improved:
            save_checkpoint(best, model, optimizer, scheduler, epoch=epoch+1, best_wer=best_wer,
                            identity=identity, config=config, bad_epochs=bad_epochs, scaler=scaler,
                            training_progress=progress)
        print(json.dumps({"model": variant, "epoch": epoch+1, "train_loss": train_loss_sum / len(train),
                          "train_wer": train_score["WER"], "val_wer": val_score["WER"],
                          "val_oov_sentences": val_score["oov_sentence_count"],
                          "peak_gpu_mib": peak, "seconds": elapsed}), flush=True)
        if bad_epochs >= settings["early_stopping_patience"]:
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("model1", "model2", "model3"))
    parser.add_argument("--rights-record", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true", help="explicit research-only CPU fallback")
    parser.add_argument("--storage-root", type=Path)
    args = parser.parse_args()
    run(args.variant, args.rights_record, args.resume, args.allow_cpu, args.storage_root)


if __name__ == "__main__":
    main()
