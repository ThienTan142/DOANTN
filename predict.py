"""Keypoint-only inference from a locally trusted trained checkpoint."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.decoding.beam_search import prefix_beam_decode
from src.decoding.greedy_decoder import greedy_decode
from src.metrics.wer import edit_counts
from src.models import build_model

ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("model1", "model2", "model3"))
    parser.add_argument("sample", type=Path, help="processed [T,137,7] NPZ")
    parser.add_argument("--decoder", choices=("greedy", "beam"), default="greedy")
    parser.add_argument("--ground-truth", help="Pipe-separated glosses, for authorized evaluation only")
    parser.add_argument("--final-freeze", type=Path, help="Required if sample is from reserved test")
    args = parser.parse_args()
    if "test" in [part.casefold() for part in args.sample.parts]:
        if args.final_freeze is None or not json.loads(args.final_freeze.read_text(encoding="utf-8")).get("approved"):
            raise PermissionError("reserved test locked; final protocol freeze required")
    checkpoint = ROOT / "checkpoints" / args.variant / "best.pt"
    expected = checkpoint.with_suffix(".pt.sha256").read_text(encoding="ascii").strip()
    if digest(checkpoint) != expected:
        raise IOError("checkpoint checksum mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    vocab_path = ROOT / "data/vocabulary.json"
    if payload["identity"]["variant"] != args.variant or payload["identity"]["vocabulary_sha256"] != digest(vocab_path):
        raise ValueError("checkpoint/vocabulary identity mismatch")
    vocabulary = json.loads(vocab_path.read_text(encoding="utf-8"))["gloss_to_id"]
    id_to_gloss = {value: key for key, value in vocabulary.items()}
    model = build_model(args.variant, len(vocabulary), payload["config"]["training"]["dropout"])
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    with np.load(args.sample, allow_pickle=False) as archive:
        features = archive["features"].copy()
    if features.ndim != 3 or features.shape[1:] != (137, 7) or not np.isfinite(features).all():
        raise ValueError("sample must be finite [T,137,7]")
    x = torch.from_numpy(features).unsqueeze(0)
    lengths = torch.tensor([len(features)])
    start = time.monotonic()
    with torch.inference_mode():
        logits, output_lengths = model(x, lengths)
        ids = (greedy_decode(logits, output_lengths)[0] if args.decoder == "greedy"
               else prefix_beam_decode(logits[0], int(output_lengths[0]), beam_size=10))
    prediction = [id_to_gloss[i] for i in ids]
    result = {"variant": args.variant, "decoder": args.decoder, "prediction": prediction,
              "seconds": time.monotonic() - start, "frames": len(features)}
    if args.ground_truth is not None:
        from scripts.audit_dataset import tokenize_gloss
        reference = tokenize_gloss(args.ground_truth)
        counts = edit_counts(reference, prediction)
        result.update({"reference": reference, **counts,
                       "sample_wer": (counts["S"] + counts["D"] + counts["I"]) / counts["N"]})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
