"""Refuse processing/training with labels changed since the encoding audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def require_encoding_integrity(root: Path) -> None:
    gate = root / "reports/encoding_gate.json"
    if not gate.is_file():
        raise PermissionError("encoding audit gate absent; run scripts.audit_encoding before processing/training")
    record = json.loads(gate.read_text(encoding="utf-8"))
    if record.get("status") != "PASS" or not record.get("inputs"):
        raise PermissionError("encoding integrity not verified")
    for name, expected in record["inputs"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError("encoding gate contains invalid input path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise PermissionError(f"encoding/label identity changed: {name}; rerun audit and review migration")
