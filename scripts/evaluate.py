"""Single final test pass after immutable checkpoint/decoder freeze."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.download_dataset import require_rights
from src.data.processed import collate, file_sha
from src.data.dataset import CompactDataset
from src.decoding.beam_search import prefix_beam_decode
from src.decoding.greedy_decoder import greedy_decode
from src.metrics.wer import corpus_wer
from src.models import build_model

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("model1", "model2", "model3"))
    parser.add_argument("--rights-record", type=Path, required=True)
    parser.add_argument("--final-freeze", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path,
                        default=Path(os.environ.get("DOANTN_STORAGE_ROOT", ROOT / "data/processed")))
    args = parser.parse_args()
    require_rights(args.rights_record)
    freeze = json.loads(args.final_freeze.read_text(encoding="utf-8"))
    if freeze.get("approved") is not True:
        raise PermissionError("final test protocol not approved")
    entry = freeze.get("models", {}).get(args.variant)
    if not entry or entry.get("decoder") not in ("greedy", "beam"):
        raise ValueError("freeze must fix model checkpoint SHA and decoder")
    checkpoint = ROOT / "checkpoints" / args.variant / "best.pt"
    if file_sha(checkpoint) != entry["checkpoint_sha256"]:
        raise ValueError("checkpoint differs from frozen model")
    vocabulary_path = ROOT / "data/vocabulary.json"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload["identity"]["variant"] != args.variant or payload["identity"]["vocabulary_sha256"] != file_sha(vocabulary_path):
        raise ValueError("checkpoint/vocabulary identity mismatch")
    dataset = CompactDataset(args.storage_root, "test", vocabulary_path, allow_final_test=True)
    expected = json.loads((ROOT / "data/splits/split_report.json").read_text(encoding="utf-8"))["split_rows"]["test"]
    if len(dataset) != expected:
        raise ValueError("test keypoints incomplete; do not produce partial official score")
    id_to_gloss = {v: k for k, v in dataset.gloss_to_id.items()}
    model = build_model(args.variant, len(id_to_gloss), payload["config"]["training"]["dropout"])
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    predictions = []
    pairs = []
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate):
            logits, lengths = model(batch["x"], batch["lengths"])
            ids = (greedy_decode(logits, lengths)[0] if entry["decoder"] == "greedy"
                   else prefix_beam_decode(logits[0], int(lengths[0]), beam_size=10))
            predicted = [id_to_gloss[j] for j in ids]
            item = batch["items"][0]
            pairs.append((item["glosses"], predicted))
            predictions.append({"key": item["key"], "reference": item["glosses"],
                                "prediction": predicted})
    metrics = corpus_wer(pairs)
    out = ROOT / "reports/predictions"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{args.variant}.jsonl"
    if target.exists():
        raise FileExistsError("final predictions already exist; no automatic test rerun")
    target.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in predictions) + "\n",
                      encoding="utf-8")
    (out / f"{args.variant}_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
