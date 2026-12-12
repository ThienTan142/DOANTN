"""TriViS 553-to-137 selection and mask-aware coordinate preparation.

Pose, face, and hand Z values have different origins. Z is centered within
its own part and is never interpreted as cross-part physical depth.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SIZES = {"left_hand": 21, "right_hand": 21, "body": 33, "face": 478}
OUT_SIZES = {"left_hand": 21, "right_hand": 21, "body": 13, "face": 82}
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12


def load_mapping(path: Path = ROOT / "configs/keypoints.yaml") -> dict[str, list[int]]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config["order"] != ["left_hand", "right_hand", "body", "face"]:
        raise ValueError("unexpected part ordering")
    result = {}
    for part in config["order"]:
        item = config[part]
        indices = sum(item.values(), []) if part == "face" else item
        if len(indices) != OUT_SIZES[part] or len(set(indices)) != len(indices):
            raise ValueError(f"wrong or duplicate {part} indices")
        if any(not isinstance(i, int) or i < 0 or i >= SIZES[part] for i in indices):
            raise ValueError(f"out-of-range {part} index")
        result[part] = indices
    assert sum(map(len, result.values())) == 137
    return result


def prepare_sequence(raw: dict[str, np.ndarray], *, min_confidence: float = 0.0) -> np.ndarray:
    """Compatibility wrapper for direct raw-to-features conversion."""
    from src.data.compact import materialize_features, select_raw137
    return materialize_features(select_raw137(raw, min_confidence=min_confidence),
                                min_confidence=min_confidence)
