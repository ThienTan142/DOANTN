"""Bounded CPU prefetch, phase timing, less frequent safe commits; original epoch_engine.py remains checkpoint-locked.

The registered base sampler/batch and accumulation define fixed update groups.
OOM can split a base batch into smaller microbatches without changing the
sample schedule or number of samples assigned to an optimizer attempt.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import random
import time

import numpy as np
import psutil
import torch

from src.data.dataset import LengthBucketBatchSampler
from src.data.processed import collate
from src.decoding.greedy_decoder import greedy_decode
from src.losses.ctc import ctc_loss
from src.metrics.wer import edit_counts
from src.training.t4_batch_policy import chunks
from src.utils.t4_speed_io import GroupPrefetch

STOP_REQUESTED = False

def request_stop(*_):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def _rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


def _guard(minimum=512):
    if psutil.virtual_memory().available < minimum*2**20:
        raise MemoryError(f"RAM floor: need{minimum}MiB at training boundary")


def _backward_base(model, dataset, indices, micro_batch, scaler, device, use_amp, id_to_gloss, phase):
    score = {key: 0 for key in ("S", "D", "I", "N", "exact")}
    weighted_loss = 0.0
    for begin in range(0, len(indices), micro_batch):
        _guard()
        input_started = time.monotonic()
        batch = collate([dataset[i] for i in indices[begin:begin+micro_batch]])
        value = batch["x"]
        if device.type == "cuda" and psutil.virtual_memory().available > 1500*2**20:
            value = value.pin_memory()
        x = value.to(device, non_blocking=device.type == "cuda")
        phase["input_cpu_seconds"] += time.monotonic()-input_started
        compute_started = time.monotonic()
        lengths = batch["lengths"]
        ids = [value for item in batch["items"] for value in item["ids"]]
        targets = torch.tensor(ids, dtype=torch.long, device=device)
        target_lengths = torch.tensor([len(item["ids"]) for item in batch["items"]])
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits, output_lengths = model(x, lengths)
        loss = ctc_loss(logits.float(), targets, output_lengths, target_lengths)
        scaler.scale(loss*len(batch["items"])).backward()
        weighted_loss += float(loss.detach())*len(batch["items"])
        phase["forward_backward_sync_seconds"] += time.monotonic()-compute_started
        metrics_started = time.monotonic()
        for item, predicted in zip(batch["items"], greedy_decode(logits.detach(), output_lengths)):
            counts = edit_counts(item["glosses"], [id_to_gloss[i] for i in predicted])
            for key in score:
                score[key] += counts[key]
        phase["metrics_seconds"] += time.monotonic()-metrics_started
        del batch, x, value, logits, loss, targets
        _guard()
    return weighted_loss, score


def train_epoch(model, optimizer, scaler, dataset, *, epoch, seed, settings, device,
                id_to_gloss, use_amp, progress=None, save_boundary=None,
                checkpoint_interval=100):
    batches = list(LengthBucketBatchSampler(dataset.records, settings["batch_size"],
                                            seed, epoch, settings["length_bucket_window"]))
    schedule_sha = hashlib.sha256(json.dumps(batches).encode("ascii")).hexdigest()
    frame_lengths = [row["frames"] for row in dataset.records]
    groups = [[i for base in batches[k:k+settings["gradient_accumulation"]] for i in base]
              for k in range(0,len(batches),settings["gradient_accumulation"])]
    global_update = (progress or {}).get("global_update", 0)
    if not progress or progress.get("epoch") != epoch or not progress.get("next_batch"):
        state = {"epoch": epoch, "next_batch": 0, "global_update": global_update,
                 "optimizer_attempts": (progress or {}).get("optimizer_attempts", 0),
                 "amp_skipped": (progress or {}).get("amp_skipped", 0),
                 "micro_batch": (progress or {}).get("micro_batch", settings["batch_size"]),
                 "schedule_sha256": schedule_sha, "loss_sum": 0.0, "seen": 0,
                 "counts": {key: 0 for key in ("S", "D", "I", "N", "exact")},
                 "seconds": 0.0, "oom_reductions": (progress or {}).get("oom_reductions", 0)}
    else:
        state = copy.deepcopy(progress)
        if state["schedule_sha256"] != schedule_sha:
            raise ValueError("resume sampler schedule identity mismatch")
    if not 0 <= state["next_batch"] <= len(batches):
        raise ValueError("resume sampler position outside epoch")
    phase = state.setdefault("runtime_phase_seconds", {})
    for name in ("prefetch_wait_seconds", "input_cpu_seconds", "forward_backward_sync_seconds",
                 "metrics_seconds", "checkpoint_seconds"):
        phase.setdefault(name, 0.)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.monotonic()
    previous_seconds = state["seconds"]

    last_save = [time.monotonic()]

    def save():
        state["seconds"] = previous_seconds + time.monotonic()-started
        if save_boundary:
            saved_at = time.monotonic()
            save_boundary(copy.deepcopy(state))
            phase["checkpoint_seconds"] += time.monotonic()-saved_at
        last_save[0] = time.monotonic()

    if state["next_batch"] == 0:
        save()
    with GroupPrefetch(dataset, groups, enabled=getattr(dataset,"prefetch_enabled",True),
                       start=state["next_batch"]//settings["gradient_accumulation"]) as prefetch:
      while state["next_batch"] < len(batches):
          if STOP_REQUESTED:
              save()
              print("T4_CONTROLLED_PAUSE_BOUNDARY",state["global_update"],flush=True)
              raise SystemExit(75)
          begin = state["next_batch"]
          end = min(begin+settings["gradient_accumulation"], len(batches))
          group = batches[begin:end]
          count = sum(len(indices) for indices in group)
          rng = _rng()
          try:
              _guard(768)
              wait_started = time.monotonic()
              items = prefetch.take(begin//settings["gradient_accumulation"])
              phase["prefetch_wait_seconds"] += time.monotonic()-wait_started
              weighted_loss = 0.0
              counts = {key: 0 for key in state["counts"]}
              execution_batches = chunks(group, state["micro_batch"],
                                         frame_lengths, model.variant)
              for indices in execution_batches:
                  loss, current = _backward_base(model, items, indices, state["micro_batch"],
                                                  scaler, device, use_amp, id_to_gloss, phase)
                  weighted_loss += loss
                  for key in counts:
                      counts[key] += current[key]
          except (MemoryError, torch.cuda.OutOfMemoryError) as error:
              # No optimizer step or running-stat updates occur inside this
              # window (the locked models use LayerNorm). Drop partial gradients
              # and rewind its RNG/sample counters before saving or retrying.
              optimizer.zero_grad(set_to_none=True)
              _restore_rng(rng)
              error.__traceback__ = None
              gc.collect()
              if device.type == "cuda":
                  torch.cuda.empty_cache()
              if isinstance(error, torch.cuda.OutOfMemoryError) and state["micro_batch"] > 1:
                  state["micro_batch"] = max(1, state["micro_batch"]//2)
                  state["oom_reductions"] += 1
                  save()
                  continue
              save()
              raise MemoryError("RAM floor or CUDA capacity: saved optimizer boundary for resume") from error
          scaler.unscale_(optimizer)
          for parameter in model.parameters():
              if parameter.grad is not None:
                  parameter.grad.div_(count)
          norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
          if not use_amp and not bool(torch.isfinite(norm)):
              optimizer.zero_grad(set_to_none=True)
              _restore_rng(rng)
              save()
              raise FloatingPointError("nonfinite FP32 gradient; boundary saved")
          scale_before = scaler.get_scale()
          scaler.step(optimizer)
          scaler.update()
          skipped = use_amp and scaler.get_scale() < scale_before
          optimizer.zero_grad(set_to_none=True)
          state["global_update"] += int(not skipped)
          state["optimizer_attempts"] += 1
          state["amp_skipped"] += int(skipped)
          state["next_batch"] = end
          state["loss_sum"] += weighted_loss
          state["seen"] += count
          for key in counts:
              state["counts"][key] += counts[key]
          if (state["optimizer_attempts"] % checkpoint_interval == 0 or end == len(batches)
                  or time.monotonic()-last_save[0] >= 120):
              save()
          if state["optimizer_attempts"] % 25 == 0 or end == len(batches):
              print(json.dumps({"stage": "train", "epoch": epoch+1, "samples": state["seen"],
                                "samples_total": len(dataset), "updates": state["global_update"],
                                "amp_skipped": state["amp_skipped"], "micro_batch": state["micro_batch"],
                                "effective_batch": settings["batch_size"]*settings["gradient_accumulation"],
                                "execution_batch_count": len(execution_batches),
                                "execution_policy": "T4_RUNTIME_SPEED_V3",
                                "elapsed_train_seconds": previous_seconds+time.monotonic()-started,
                                "runtime_phase_seconds": phase,
                                "loss": state["loss_sum"]/state["seen"],
                                "gradient_norm": float(norm) if torch.isfinite(norm) else None,
                                "ram_available_mib": round(psutil.virtual_memory().available/2**20)}), flush=True)
    state["seconds"] = previous_seconds+time.monotonic()-started
    return state
