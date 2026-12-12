"""Strict, read-only CSV/label audit. No tensor columns or label repair.

Heuristics identify review candidates, never establish mojibake by themselves.
Authoritative source SHA and Parquet metadata are checked separately.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from scripts.audit_dataset import tokenize_gloss
from scripts.download_dataset import REPO, REVISION, sha

ROOT = Path(__file__).resolve().parents[1]
MARKERS = ("á»", "áº", "Ä‘", "Æ°", "Æ¡", "â€", "ðŸ", "Ã©", "Ã´", "Ã¡", "Ã£", "Â ")
LABEL_FIELDS = {"Sign_sentence", "gloss", "before", "after"}


def strict_csv(path: Path) -> tuple[list[str], list[list[str]], dict]:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig", errors="strict")
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=",", strict=True)
    header = next(reader)
    if len(header) == 1 and (";" in header[0] or "\t" in header[0]):
        raise ValueError(f"unexpected CSV delimiter: {path}")
    if not header or len(set(header)) != len(header):
        raise ValueError(f"empty/duplicate CSV header: {path}")
    rows = list(reader)
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"CSV missing/extra columns: {path}")
    return header, rows, {"encoding": "UTF-8-SIG" if raw.startswith(b"\xef\xbb\xbf") else "UTF-8",
                          "bom": raw.startswith(b"\xef\xbb\xbf"), "delimiter": ",",
                          "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                          "rows": len(rows), "columns": len(header), "strict_parse": "PASS"}


def issues_in(value: str) -> list[str]:
    result = []
    if "\ufffd" in value:
        result.append("replacement_character")
    if any(ud.category(c) == "Cc" and c not in "\r\n\t" for c in value):
        result.append("unusual_control")
    if any(c in value for c in "\r\n\t"):
        result.append("embedded_newline_or_tab")
    if value != ud.normalize("NFC", value):
        result.append("non_nfc")
    if value != value.strip():
        result.append("edge_whitespace")
    if any(marker in value for marker in MARKERS):
        result.append("possible_mojibake_needs_evidence")
    if "\ufeff" in value:
        result.append("embedded_bom")
    return result


def mojibake_candidate(value: str) -> str | None:
    if not any(m in value for m in MARKERS):
        return None
    for codec in ("cp1252", "latin1"):
        try:
            candidate = value.encode(codec, errors="strict").decode("utf-8", errors="strict")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if candidate != value and not any(m in candidate for m in MARKERS) and not issues_in(candidate):
            return candidate
    return None


def audit_csv(path: Path, issues: list[dict]) -> dict:
    try:
        header, rows, info = strict_csv(path)
    except (UnicodeDecodeError, csv.Error, ValueError, StopIteration) as error:
        issues.append({"file": str(path), "row": 0, "field": "", "issue": "invalid_encoding_or_csv",
                       "value": str(error), "candidate": "", "action": "MANUAL_REVIEW"})
        return {"file": str(path), "strict_parse": "FAIL", "error": str(error)}
    counts = Counter()
    affected = set()
    for number, row in enumerate(rows, 2):
        for field, value in zip(header, row):
            for issue in issues_in(value):
                counts[issue] += 1
                affected.add(number)
                issues.append({"file": str(path), "row": number, "field": field, "issue": issue,
                               "value": value, "candidate": mojibake_candidate(value) or "",
                               "action": "REVIEW_NOT_AUTO_REPAIR" if "mojibake" in issue else "AUDITED"})
        if "Sign_sentence" in header:
            label = row[header.index("Sign_sentence")]
            try:
                tokens = tokenize_gloss(label)
                counts["multiword_gloss_tokens"] += sum(" " in g for g in tokens)
            except ValueError:
                counts["empty_gloss_segment_rows"] += 1
    return {"file": str(path), **info, "affected_rows": len(affected), "findings": dict(counts)}


def source_comparison(source_root: Path, *, fetch: bool) -> list[dict]:
    records = []
    source = json.loads((ROOT / "data/raw/SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    for item in source["files"]:
        if not item["path"].endswith(".csv"):
            continue
        path = ROOT / item["path"]
        local_sha = sha(path)
        record = {"file": str(path), "local_sha256": local_sha,
                  "original_manifest_sha256": item["sha256"],
                  "matches_download_manifest": local_sha == item["sha256"],
                  "url": f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/labels/{path.name}"}
        # Source paths are verified against the audited source manifest; no
        # remote data other than the four public CSV annotations are fetched.
        if fetch:
            digest = hashlib.sha256()
            size = 0
            try:
                with urlopen(record["url"], timeout=30) as response:
                    for block in iter(lambda: response.read(2**20), b""):
                        size += len(block)
                        if size > item["bytes"]:
                            raise ValueError("upstream CSV exceeds pinned size")
                        digest.update(block)
                record.update(remote_bytes=size, remote_sha256=digest.hexdigest(),
                              matches_official=local_sha == digest.hexdigest() and size == item["bytes"])
            except Exception as error:
                record["remote_error"] = f"{type(error).__name__}: {error}"
        records.append(record)
    return records


def vocab_audit(split_root: Path, vocabulary: Path) -> dict:
    vocab = json.loads(vocabulary.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)
    mapping = vocab["gloss_to_id"]
    if vocab["blank_id"] != 0 or sorted(mapping.values()) != list(range(1, len(mapping)+1)):
        raise ValueError("blank or gloss IDs invalid/duplicate/noncontiguous")
    reverse = {v: k for k, v in mapping.items()}
    if any(reverse[value] != key for key, value in mapping.items()):
        raise ValueError("vocabulary round-trip failed")
    frequencies = Counter()
    validation = []
    changes = Counter()
    for name in ("train", "validation"):
        header, rows, _ = strict_csv(split_root / f"{name}.csv")
        for values in rows:
            row = dict(zip(header, values))
            tokens = tokenize_gloss(row["Sign_sentence"])
            after = tokenize_gloss(ud.normalize("NFC", row["Sign_sentence"]))
            changes[name] += int(tokens != after)
            if name == "train":
                frequencies.update(tokens)
            else:
                validation.append(tokens)
    if any(changes.values()):
        raise ValueError("NFC copy changes effective tokenization; explicit migration required")
    if set(mapping) != set(frequencies):
        raise ValueError("vocabulary differs from train-only labels")
    expected_mapping = {g: i+1 for i, g in enumerate(sorted(frequencies))}
    if mapping != expected_mapping:
        raise ValueError("vocabulary IDs differ from deterministic train encoder")
    tokens_val = sum(len(row) for row in validation)
    missing = sum(g not in mapping for row in validation for g in row)
    missing_sentences = sum(any(g not in mapping for g in row) for row in validation)
    stats = {"unique_gloss": len(mapping), "train_tokens": sum(frequencies.values()),
             "singleton_gloss": sum(v == 1 for v in frequencies.values()),
             "frequency_lt5": sum(v < 5 for v in frequencies.values()),
             "validation_tokens": tokens_val, "validation_oov_tokens": missing,
             "validation_oov_token_rate": missing/tokens_val,
             "validation_oov_sentence_rate": missing_sentences/len(validation),
             "fixed_vocabulary_wer_lower_bound": missing/tokens_val,
             "ctc_blank_id": 0, "head_dimension": len(mapping)+1}
    return {"before": stats, "after_nfc": stats.copy(), "effective_label_changes": dict(changes),
            "mapping_roundtrip": "PASS", "train_only_vocabulary": "PASS", "duplicate_ids": 0,
            "duplicate_json_keys": 0, "vocabulary_sha256": sha(vocabulary),
            "frequency": dict(frequencies), "test_used_for_repair_selection": False}


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def audit_local_metadata(storage: Path) -> dict:
    from scripts.prepare_dataset import load_whitelist
    whitelist = load_whitelist(ROOT / "data/splits")
    checked = 0
    for path in sorted((storage / "shards").glob("*.manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for item in manifest["samples"]:
            row = whitelist[item["key"]]
            if (item["glosses"] != tokenize_gloss(row["Sign_sentence"]) or
                item["split"] != row["split"] or item["sentence_id"] != row["ID_sentence"]):
                raise ValueError(f"compact metadata identity mismatch: {item['key']}")
            checked += 1
    parquet_results = []
    # Metadata columns only, on already downloaded and source-SHA-verified files.
    from src.data.parquet_loader import scan_front_metadata
    inventory = json.loads((ROOT / "configs/shard_inventory.json").read_text(encoding="utf-8"))["shards"]
    pinned = {Path(x["path"]).name: x for x in inventory}
    for path in sorted((storage.parent / "staging/data").glob("*.parquet")):
        if sha(path) != pinned[path.name]["sha256"]:
            raise ValueError(f"local Parquet source SHA mismatch: {path}")
        rows = scan_front_metadata(path, whitelist)
        parquet_results.append({"file": str(path), "selected_metadata_rows": len(rows),
                                "glosses_match_csv": True, "tensor_columns_read": False})
    return {"compact_manifest_samples_checked": checked, "compact_glosses_match_split": True,
            "parquet": parquet_results, "test_tensors_read": False}


def derived_integrity() -> dict:
    from scripts.build_splits import canon, read_front, split_rows
    from src.data.csv_io import annotation_rows
    sources = [ROOT / "data/raw/labels" / f"Dataset_full_{scene}.csv" for scene in ("lab", "real")]
    rows, rejected = read_front(sources)
    source_by_key = {row["Sentence_video_path"]: row for row in rows}
    groups = {}
    assignments = {}
    checked = Counter()
    for name in ("train", "validation", "test"):
        for row in annotation_rows(ROOT / "data/splits" / f"{name}.csv", {"Sentence_video_path", "Sign_sentence"}):
            key = row["Sentence_video_path"]
            if key in assignments or row != source_by_key[key]:
                raise ValueError(f"source/split mismatch or duplicate stable key: {key}")
            assignments[key] = name
            identities = [("sentence", row["ID_sentence"]),
                          ("gloss", tuple(canon(g) for g in tokenize_gloss(row["Sign_sentence"]))),
                          ("transcript", canon(row["Sentence"])),
                          ("recording", row["scene"], row["group"], row["ID_video"], row["video_belong_id"])]
            for identity in identities:
                if identity in groups and groups[identity] != name:
                    raise ValueError(f"cross-split leakage: {identity}")
                groups[identity] = name
            checked[name] += 1
    if set(assignments) != set(source_by_key):
        raise ValueError("split coverage differs from accepted Front source metadata")
    actual_rejected = list(annotation_rows(ROOT / "data/splits/rejected_annotations.csv", {"reason"}))
    if actual_rejected != rejected:
        raise ValueError("quarantine differs from current source/segmentation rule")
    # Reproduce the registered seed42 protocol in memory; never rewrite split.
    result, _ = split_rows(rows, seed=42)
    rebuilt = {row["Sentence_video_path"]: name for name, values in result.items() for row in values}
    if assignments != rebuilt:
        raise ValueError("seed42 split reproduction mismatch")
    kinds = Counter()
    examples = []
    for row in rejected:
        value = row["Sign_sentence"]
        if not value.strip():
            kind = "empty_sequence"
        elif value.rstrip().endswith("|"):
            kind = "trailing_empty_segment"
        elif value.lstrip().startswith("|"):
            kind = "leading_empty_segment"
        else:
            kind = "interior_empty_segment"
        kinds[kind] += 1
        if len(examples) < 6:
            examples.append({"key": row["Sentence_video_path"], "label": value, "reason": kind})
    return {"split_source_stable_id_check": "PASS", "seed42_split_reproduction": "PASS",
            "leakage_check_sentence_gloss_transcript_recording": "PASS", "rows": dict(checked),
            "quarantine_rows": len(rejected), "quarantine_types": dict(kinds),
            "quarantine_examples": examples, "test_access": "metadata_only_for_integrity_and_leakage"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-official", action="store_true")
    parser.add_argument("--measure-models", action="store_true")
    parser.add_argument("--storage-root", type=Path, default=Path("storage/processed"))
    args = parser.parse_args()
    output = ROOT / "reports"
    # An interrupted or failed re-audit must never leave an old PASS gate
    # active. Data, manifests, and prior evidence remain untouched.
    pending = output / "encoding_gate.json.writing"
    pending.write_text(json.dumps({"status": "AUDITING", "inputs": {}}), encoding="utf-8")
    pending.replace(output / "encoding_gate.json")
    issues = []
    paths = sorted({* (ROOT / "data").rglob("*.csv"), * (ROOT / "reports").rglob("*.csv")})
    # Prior audit outputs are not source inputs; corrected/Excel exports are
    # audited by repair_encoding after writing and never recursively re-exported.
    paths = [p for p in paths if "corrected" not in p.parts and "encoding" not in p.parts and p.name not in
             {"encoding_issues.csv", "gloss_normalization_mapping.csv"}]
    result = {"files": [audit_csv(p, issues) for p in paths],
              "official_source": source_comparison(ROOT / "data/raw/labels", fetch=args.fetch_official),
              "metadata": audit_local_metadata(args.storage_root),
              "derived_integrity": derived_integrity()}
    vocab = vocab_audit(ROOT / "data/splits", ROOT / "data/vocabulary.json")
    if args.measure_models:
        import gc
        import psutil
        from src.models.architectures import build_model
        measurements = {}
        for name in ("model1", "model2", "model3"):
            if psutil.virtual_memory().available < 512*2**20:
                raise MemoryError("RAM floor512 MiB before model count")
            model = build_model(name, vocab["before"]["unique_gloss"])
            measurements[name] = {"parameters": sum(p.numel() for p in model.parameters()),
                                  "head_out_features": model.head.out_features}
            del model
            gc.collect()
        vocab.update(models_before=measurements, models_after_nfc=measurements,
                     architecture_sha256=sha(ROOT / "src/models/architectures.py"))
    with (output / "encoding_issues.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "row", "field", "issue", "value", "candidate", "action"])
        writer.writeheader()
        writer.writerows(issues)
    (output / "encoding_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "vocabulary_before_after.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    critical = {"invalid_encoding_or_csv", "replacement_character", "unusual_control",
                "possible_mojibake_needs_evidence", "embedded_bom"}
    if any(item["issue"] in critical for item in issues):
        raise ValueError("unresolved encoding issues; gate not opened")
    if not all(item["matches_download_manifest"] for item in result["official_source"]):
        raise ValueError("source differs from original pinned download")
    if args.fetch_official and not all(item.get("matches_official") for item in result["official_source"]):
        raise ValueError("official source comparison not verified")
    inputs = ([Path(item["file"]) for item in result["official_source"]] +
              list((ROOT / "data/splits").glob("*.csv")) +
              [ROOT / "data/vocabulary.json", ROOT / "data/splits/split_report.json"] +
              [ROOT / name for name in ("scripts/audit_dataset.py", "scripts/build_splits.py",
                                       "scripts/prepare_dataset.py", "scripts/audit_encoding.py",
                                       "src/data/csv_io.py", "src/data/label_integrity.py",
                                       "src/data/arrow_numpy.py",
                                       "src/data/parquet_loader.py")])
    gate = {"status": "PASS", "source_revision": REVISION,
            "effective_gloss_changes": 0, "test_tensors_used": False,
            "inputs": {p.relative_to(ROOT).as_posix(): sha(p) for p in inputs}}
    temporary = output / "encoding_gate.json.writing"
    temporary.write_text(json.dumps(gate, indent=2), encoding="utf-8")
    temporary.replace(output / "encoding_gate.json")
    print(json.dumps({"files": len(paths), "issues": len(issues), "vocabulary": vocab["before"],
                      "metadata": result["metadata"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
