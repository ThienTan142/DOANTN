"""Retries only genuinely transient operations, with a hard cap."""
from __future__ import annotations

import time
from typing import Callable, TypeVar

from src.utils.error_classifier import classify

T = TypeVar("T")


def run_with_retry(action: Callable[[], T], *, max_attempts: int = 5,
                   sleep: Callable[[float], None] = time.sleep) -> tuple[T, int]:
    if not 1 <= max_attempts <= 5:
        raise ValueError("retry cap must be 1..5")
    for attempt in range(1, max_attempts + 1):
        try:
            return action(), attempt
        except Exception as error:
            if classify(error) != "TRANSIENT" or attempt == max_attempts:
                raise
            sleep(min(2 ** (attempt - 1), 16))
    raise AssertionError("unreachable")
