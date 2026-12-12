"""Explicit UTF-8/BOM and strict column-count guards for annotation CSVs."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator


def annotation_rows(path: Path, required: set[str]) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8-sig", errors="strict", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=",", strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not required.issubset(fields):
            raise ValueError(f"duplicate/missing CSV columns: {path}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"missing/extra CSV columns at line {reader.line_num}: {path}")
            yield row
