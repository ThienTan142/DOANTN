"""Compact 137x4 storage contract and float32 materialization to 137x7.

Storage contains observed XYZ and confidence only. No normalized coordinates,
velocity, temporal resampling, or synthetic landmarks are written to disk.
"""
from __future__ import annotations

import numpy as np

from src.data.keypoints import OUT_SIZES, SIZES, load_mapping

PARTS = ("left_hand", "right_hand", "body", "face")
OFFSETS = ((0, 21), (21, 42), (42, 55), (55, 137))


def select_raw137(raw: dict[str, np.ndarray], *, min_confidence: float = 0.0) -> np.ndarray:
    """Select observed source coordinates; invalid points become exactly zero."""
    mapping = load_mapping()
    selected = []
    frame_count = None
    for part in PARTS:
        source = "pose" if part == "body" else part
        points = np.asarray(raw[source + "_pts"], dtype=np.float32)
        confidence = np.asarray(raw[source + "_conf"], dtype=np.float32)
        if points.ndim != 3 or points.shape[1:] != (SIZES[part], 3):
            raise ValueError(f"{source}_pts must have shape [T,{SIZES[part]},3]")
        if confidence.shape != points.shape[:2]:
            raise ValueError(f"{source}_conf shape mismatch")
        if frame_count is None:
            frame_count = len(points)
        elif frame_count != len(points):
            raise ValueError("frame lengths differ between parts")
        ids = mapping[part]
        xyz = points[:, ids]
        conf = confidence[:, ids]
        valid = np.isfinite(xyz).all(axis=2) & np.isfinite(conf) & (conf > min_confidence)
        out = np.zeros((len(points), OUT_SIZES[part], 4), dtype=np.float32)
        out[:, :, :3] = np.where(valid[:, :, None], xyz, 0)
        out[:, :, 3] = np.where(valid, np.clip(conf, 0, 1), 0)
        selected.append(out)
    if not frame_count:
        raise ValueError("zero frames")
    result = np.concatenate(selected, axis=1)
    if result.shape != (frame_count, 137, 4) or not np.isfinite(result).all():
        raise ValueError("invalid compact tensor")
    return result


def materialize_features(compact: np.ndarray, *, min_confidence: float = 0.0) -> np.ndarray:
    """Normalize XY once per sequence and compute motion in FP32 at load time."""
    raw = np.asarray(compact)
    if raw.ndim != 3 or raw.shape[1:] != (137, 4) or len(raw) == 0:
        raise ValueError("compact must have shape [T,137,4] with T>0")
    x = raw.astype(np.float32, copy=False)
    confidence = x[:, :, 3]
    valid = (np.isfinite(x[:, :, :3]).all(axis=2) & np.isfinite(confidence) &
             (confidence > min_confidence))
    body_shoulders = x[:, [43, 44], :3]
    shoulder_valid = valid[:, 43] & valid[:, 44]
    widths = np.linalg.norm(body_shoulders[:, 0, :2] - body_shoulders[:, 1, :2], axis=1)
    shoulder_valid &= np.isfinite(widths) & (widths > 1e-4)
    if shoulder_valid.any():
        center = np.median(body_shoulders[shoulder_valid, :, :2].mean(axis=1), axis=0)
        scale = float(np.median(widths[shoulder_valid]))
        pose_z_fallback = float(np.median(body_shoulders[shoulder_valid, :, 2].mean(axis=1)))
    else:
        center = np.array([0.5, 0.5], dtype=np.float32)
        scale = 1.0
        pose_z_fallback = 0.0
    xyz = np.zeros((len(x), 137, 3), dtype=np.float32)
    xyz[:, :, :2] = (x[:, :, :2] - center) / scale
    for part, (begin, end) in zip(PARTS, OFFSETS):
        if part == "body":
            anchor = np.where(shoulder_valid, body_shoulders[:, :, 2].mean(axis=1),
                              pose_z_fallback)
        else:
            observed = valid[:, begin]
            fallback = float(np.median(x[observed, begin, 2])) if observed.any() else 0.0
            anchor = np.where(observed, x[:, begin, 2], fallback)
        xyz[:, begin:end, 2] = x[:, begin:end, 2] - anchor[:, None]
    xyz[~valid] = 0
    motion = np.zeros_like(xyz)
    both = valid[1:] & valid[:-1]
    motion[1:] = np.where(both[:, :, None], xyz[1:] - xyz[:-1], 0)
    result = np.empty((len(x), 137, 7), dtype=np.float32)
    result[:, :, :3] = xyz
    result[:, :, 3] = np.where(valid, np.clip(confidence, 0, 1), 0)
    result[:, :, 4:] = motion
    if not np.isfinite(result).all():
        raise ValueError("nonfinite materialized features")
    return result
