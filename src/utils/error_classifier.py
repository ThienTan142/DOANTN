"""Classify failures without turning security or permission blocks into retries."""
from __future__ import annotations

import subprocess


def classify(error: BaseException | str) -> str:
    message = str(error).lower()
    if isinstance(error, (PermissionError, MemoryError)) or any(token in message for token in (
        "winerror 4551", "application control", "code integrity", "rights record",
        "license", "403 forbidden", "not authorized", "cuda unavailable",
        "ram floor", "disk floor",
        "data_pause_requested_after_verified_commit",
    )):
        return "BLOCKED"
    if isinstance(error, (TimeoutError, ConnectionError)) or any(token in message for token in (
        "connection reset", "timed out", "temporary failure", "http 429", "http 500",
        "http 502", "http 503", "http 504",
    )):
        return "TRANSIENT"
    if isinstance(error, (ValueError, FileNotFoundError, MemoryError, OSError,
                          subprocess.CalledProcessError)):
        return "REPAIRABLE"
    return "REPAIRABLE"
