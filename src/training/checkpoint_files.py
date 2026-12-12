"""Lightweight checkpoint discovery for controllers without importing torch."""
from pathlib import Path


def checkpoint_present(path: Path) -> bool:
    """Partial or previous pairs still belong to an existing training run."""
    return any(candidate.exists() for candidate in (
        path, path.with_suffix(path.suffix + ".sha256"),
        path.with_suffix(path.suffix + ".previous"),
        path.with_suffix(path.suffix + ".previous.sha256")))
