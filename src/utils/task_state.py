"""Atomic task ledger; never overwrites a malformed state or a live worker."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

STATUSES = {"PENDING", "RUNNING", "SUCCESS", "FAILED_RETRYABLE",
            "BLOCKED", "SKIPPED_DEPENDENCY"}


def fingerprint(paths: list[Path], values: dict | None = None) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: str(item)):
        digest.update(str(path.resolve()).encode("utf-8"))
        if path.is_file():
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        else:
            digest.update(b"MISSING")
    digest.update(json.dumps(values or {}, sort_keys=True, default=str).encode("utf-8"))
    return digest.hexdigest()


class TaskStore:
    def __init__(self, path: Path):
        self.path = path
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("schema") != 1 or not isinstance(data.get("tasks"), dict):
                raise ValueError("invalid project state; original file preserved")
            self.data = data
        else:
            self.data = {"schema": 1, "tasks": {}}

    def get(self, name: str) -> dict:
        return self.data["tasks"].get(name, {"status": "PENDING", "attempt_count": 0})

    def update(self, name: str, status: str, **details) -> None:
        if status not in STATUSES:
            raise ValueError(status)
        item = {**self.get(name), **details, "status": status,
                "updated_unix": time.time()}
        updated = {**self.data, "tasks": {**self.data["tasks"], name: item}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".writing")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(updated, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            self.data = updated
        except OSError:
            # The previous state remains intact if this write failed.
            raise

    def verified_success(self, name: str, input_sha: str, outputs: list[Path]) -> bool:
        previous = self.get(name)
        return (previous["status"] == "SUCCESS" and previous.get("input_sha256") == input_sha
                and previous.get("output_sha256") == fingerprint(outputs))
