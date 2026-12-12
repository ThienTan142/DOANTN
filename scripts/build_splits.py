"""Metadata-only Front split with connected leakage groups and train-only vocab."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from scripts.audit_dataset import tokenize_gloss
from src.data.csv_io import annotation_rows

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["Sentence_video_path", "ID_video", "ID_sentence", "group", "view",
          "scene", "video_belong_id", "Sentence", "Sign_sentence", "Category"]


class DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def canon(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def read_front(paths: list[Path]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    rows = []
    rejected = []
    for path in paths:
        for row in annotation_rows(path, set(FIELDS)):
            if row["view"].strip().casefold() == "front":
                try:
                    tokenize_gloss(row["Sign_sentence"])
                except ValueError as exc:
                    rejected.append({**{field: row[field] for field in FIELDS},
                                     "reason": str(exc)})
                    continue
                rows.append({field: row[field] for field in FIELDS})
    return rows, rejected


def split_rows(rows: list[dict[str, str]], seed: int = 42) -> tuple[dict[str, list[dict]], dict]:
    if not rows:
        raise ValueError("no Front rows")
    dsu = DSU(len(rows))
    seen = {}
    keys = []
    for i, row in enumerate(rows):
        # Connect matching sentence IDs, exact gloss sequences, transcripts,
        # or recording identity. The same recording never crosses splits.
        identity = [
            ("sentence", row["ID_sentence"]),
            ("gloss", tuple(canon(g) for g in tokenize_gloss(row["Sign_sentence"]))),
            ("transcript", canon(row["Sentence"])),
            ("recording", row["scene"], row["group"], row["ID_video"], row["video_belong_id"]),
        ]
        keys.append(identity)
        for key in identity:
            if key in seen:
                dsu.union(i, seen[key])
            else:
                seen[key] = i
    components = defaultdict(list)
    for i, row in enumerate(rows):
        components[dsu.find(i)].append(row)
    chunks = list(components.values())
    random.Random(seed).shuffle(chunks)
    chunks.sort(key=len, reverse=True)
    result = {name: [] for name in ("train", "validation", "test")}
    targets = {"train": 0.8 * len(rows), "validation": 0.1 * len(rows),
               "test": 0.1 * len(rows)}
    for chunk in chunks:
        name = max(result, key=lambda k: (targets[k] - len(result[k])) / targets[k])
        result[name].extend(chunk)
    # Verify every connected key remains in exactly one split.
    assignment = {}
    for name, split in result.items():
        for row in split:
            identity = [("sentence", row["ID_sentence"]),
                        ("gloss", tuple(canon(g) for g in tokenize_gloss(row["Sign_sentence"]))),
                        ("transcript", canon(row["Sentence"])),
                        ("recording", row["scene"], row["group"], row["ID_video"], row["video_belong_id"])]
            for key in identity:
                if key in assignment and assignment[key] != name:
                    raise AssertionError(f"leakage: {key}")
                assignment[key] = name
    train_tokens = [g for row in result["train"] for g in tokenize_gloss(row["Sign_sentence"])]
    vocabulary = {gloss: i + 1 for i, gloss in enumerate(sorted(set(train_tokens)))}
    def oov_stats(split: list[dict]) -> dict:
        tokens = [g for row in split for g in tokenize_gloss(row["Sign_sentence"])]
        sentences_oov = sum(any(g not in vocabulary for g in tokenize_gloss(row["Sign_sentence"]))
                            for row in split)
        missing = sum(g not in vocabulary for g in tokens)
        return {"token_oov_count": missing, "token_oov_rate": missing / len(tokens) if tokens else None,
                "sentence_oov_count": sentences_oov,
                "sentence_oov_rate": sentences_oov / len(split) if split else None,
                "fixed_vocabulary_wer_lower_bound": missing / len(tokens) if tokens else None}
    report = {"seed": seed, "method": "Front metadata connected groups by sentence ID, gloss sequence, transcript, recording",
              "group_count": len(chunks), "split_rows": {k: len(v) for k, v in result.items()},
              "vocabulary_size_train_only": len(vocabulary),
              "oov_metadata_only": {k: oov_stats(v) for k, v in result.items()},
              "signer_independent_verified": False, "test_tensor_accessed": False}
    return result, {"report": report, "vocabulary": vocabulary}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_split(result: dict, details: dict, output: Path, rejected: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    files = [output / f"{name}.csv" for name in ("train", "validation", "test")]
    files += [output.parent / "vocabulary.json"]
    rejected_path = output / "rejected_annotations.csv"
    if any(path.exists() for path in files + [rejected_path, output / "split_report.json"]):
        raise FileExistsError("frozen split or vocabulary already exists; refusing overwrite")
    for name, path in zip(("train", "validation", "test"), files[:3]):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(result[name])
    files[3].write_text(json.dumps({"blank_id": 0, "gloss_to_id": details["vocabulary"]},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    with rejected_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS + ["reason"])
        writer.writeheader()
        writer.writerows(rejected)
    files.append(rejected_path)
    details["report"]["rejected_front_rows"] = len(rejected)
    details["report"]["rejection_policy"] = "quarantine malformed gloss; original CSV unchanged"
    details["report"]["sha256"] = {path.name: sha(path) for path in files}
    (output / "split_report.json").write_text(json.dumps(details["report"], ensure_ascii=False, indent=2),
                                               encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=ROOT / "data/raw/labels")
    parser.add_argument("--output", type=Path, default=ROOT / "data/splits")
    args = parser.parse_args()
    paths = [args.labels / name for name in ("Dataset_full_lab.csv", "Dataset_full_real.csv")]
    rows, rejected = read_front(paths)
    result, details = split_rows(rows)
    write_split(result, details, args.output, rejected)
    print(json.dumps(details["report"], ensure_ascii=False))


if __name__ == "__main__":
    main()
