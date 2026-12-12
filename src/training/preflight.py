"""Require the actual CUDA training path to pass before main training."""
import hashlib
import json
from pathlib import Path


def require_gpu_smoke(root: Path, torch_version: str, cuda_build: str) -> None:
    path = root / "reports/gpu_train_smoke.json"
    if not path.is_file():
        raise PermissionError("GPU training smoke absent; main training remains locked")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("torch") != torch_version or record.get("cuda") != cuda_build:
        raise PermissionError("GPU smoke runtime differs from selected training runtime")
    inputs = {"model_source_sha256": "src/models/architectures.py",
              "epoch_engine_sha256": "src/training/epoch_engine.py",
              "training_config_sha256": "configs/base.yaml", "vocabulary_sha256": "data/vocabulary.json"}
    for key, name in inputs.items():
        if record.get(key) != hashlib.sha256((root / name).read_bytes()).hexdigest():
            raise PermissionError(f"GPU smoke stale after {name} changed")
    models = record.get("models", [])
    if {m.get("variant") for m in models} != {"model1", "model2", "model3"} or len(models) != 3:
        raise PermissionError("GPU smoke must cover exactly all three models")
    if any(m.get("optimizer_updates") != 1 or m.get("sampler_rng_optimizer_scaler_restore") != "PASS"
           or m.get("reload_max_logit_error") != 0 or not m.get("head_bias_max_delta", 0) > 0
           for m in models):
        raise PermissionError("GPU training/checkpoint smoke not verified")
