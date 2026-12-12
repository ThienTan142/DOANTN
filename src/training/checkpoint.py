"""Atomic checkpoints with state identities and training RNG."""
from __future__ import annotations
import hashlib
import os
import random
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from src.training.checkpoint_files import checkpoint_present


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_pair(path: Path) -> bool:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not path.is_file() or not sidecar.is_file():
        return False
    try:
        expected = sidecar.read_text(encoding="ascii").strip()
    except UnicodeError:
        return False
    return checksum(path) == expected


def _write_hash(path: Path, digest: str) -> Path:
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="ascii") as handle:
        handle.write(digest + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return temporary


def save_checkpoint(path: Path, model, optimizer, scheduler, *, epoch: int, best_wer: float,
                    identity: dict, config: dict, bad_epochs: int = 0, scaler=None,
                    training_progress: dict | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scheduler": scheduler.state_dict(), "epoch": epoch,
               "best_wer": best_wer, "bad_epochs": bad_epochs,
               "amp_scaler": scaler.state_dict() if scaler is not None else None,
               "training_progress": training_progress,
               "identity": identity, "config": config,
               "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
               "torch_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    temp = path.with_suffix(".writing")
    with temp.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    digest = checksum(temp)
    # Keep a valid current pair until the previous pair is fully committed.
    # Moving its two files separately can otherwise strand both pairs.
    prior = path.with_suffix(path.suffix + ".previous")
    prior_hash = prior.with_suffix(prior.suffix + ".sha256")
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if _valid_pair(path):
        prior_temp = prior.with_name(prior.name + ".writing")
        with path.open("rb") as source, prior_temp.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=4*1024*1024)
            destination.flush()
            os.fsync(destination.fileno())
        old_digest = sidecar.read_text(encoding="ascii").strip()
        if checksum(prior_temp) != old_digest:
            raise IOError("checkpoint backup copy failed checksum; current pair preserved")
        prior_hash_temp = _write_hash(prior_hash, old_digest)
        os.replace(prior_temp, prior)
        os.replace(prior_hash_temp, prior_hash)
    elif checkpoint_present(path):
        if not _valid_pair(prior):
            raise IOError("refusing to replace checkpoint without an intact current or previous pair")
        # Preserve interrupted/corrupt current artifacts for diagnosis. Do not
        # rotate them over the valid fallback we just resumed from.
        suffix = ".unverified." + uuid4().hex
        for existing in (path, sidecar):
            if existing.exists():
                os.replace(existing, existing.with_name(existing.name + suffix))
    hash_temp = _write_hash(sidecar, digest)
    os.replace(temp, path)
    os.replace(hash_temp, sidecar)
    return digest


def load_checkpoint(path: Path, model, optimizer, scheduler, identity: dict, scaler=None) -> dict:
    if not _valid_pair(path):
        previous = path.with_suffix(path.suffix + ".previous")
        if _valid_pair(previous):
            path = previous
        else:
            raise IOError("no intact current or previous checkpoint")
    expected = path.with_suffix(path.suffix + ".sha256").read_text(encoding="ascii").strip()
    actual = checksum(path)
    if actual != expected:
        raise IOError("checkpoint checksum mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["identity"] != identity:
        raise ValueError("checkpoint model/data/vocabulary/split identity mismatch")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    device = next(model.parameters()).device
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)
    scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None:
        if payload.get("amp_scaler") is None:
            raise ValueError("checkpoint missing AMP scaler state")
        scaler.load_state_dict(payload["amp_scaler"])
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(payload["torch_rng"])
    if payload["cuda_rng"] is not None and torch.cuda.is_available():
        if len(payload["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device count mismatch; controlled resume required")
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return payload
