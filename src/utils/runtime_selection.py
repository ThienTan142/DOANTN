"""Select a local CUDA interpreter without replacing the CPU environment."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def cuda_interpreter(root: Path = ROOT) -> Path:
    override = os.environ.get("DOANTN_CUDA_PYTHON")
    if override:
        return Path(override)
    path = root / "configs/local_cuda_runtime.json"
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("enabled") is not True or not record.get("python_executable"):
            raise ValueError("local CUDA runtime selection is incomplete")
        return Path(record["python_executable"])
    return root / ".venv-cuda/Scripts/python.exe"
