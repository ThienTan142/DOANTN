"""Metadata-only audit of the four published TriViS label CSVs.

This script never opens Parquet tensors or treats Vietnamese transcript words as glosses.
"""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET_FILES = ("Dataset_full_lab.csv", "Dataset_full_real.csv")
VOCAB_FILES = ("Vocabulary_full_lab.csv", "Vocabulary_full_real.csv")


def tokenize_gloss(value: str) -> list[str]:
    """Keep multiword glosses intact; the dataset uses a pipe separator."""
    if not value or not value.strip():
        raise ValueError("empty gloss sequence")
    tokens = [unicodedata.normalize("NFC", part.strip()) for part in value.split("|")]
    if any(not token for token in tokens):
        raise ValueError("empty gloss between pipe separators")
    return tokens


def audit_files(paths: list[Path]) -> dict:
    counts = Counter()
    by_view, by_scene, by_group, by_category = Counter(), Counter(), Counter(), Counter()
    token_frequency, length_distribution = Counter(), Counter()
    front_token_frequency = Counter()
    paths_seen, takes, sentence_ids, gloss_sequences = set(), set(), set(), set()
    sentence_glosses: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    take_views: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    anomalies: list[dict[str, str | int]] = []

    for path in paths:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"Sentence_video_path", "ID_video", "ID_sentence", "group",
                        "view", "scene", "Sentence", "Sign_sentence", "Category"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{path}: missing columns {sorted(required - set(reader.fieldnames or []))}")
            for line, row in enumerate(reader, start=2):
                counts["clip_count"] += 1
                counts[f"rows_in_{path.name}"] += 1
                view = (row["view"] or "").strip().lower()
                scene = (row["scene"] or "").strip().lower()
                group = (row["group"] or "").strip().lower()
                category = (row["Category"] or "").strip()
                video = (row["Sentence_video_path"] or "").strip()
                sentence_id = (row["ID_sentence"] or "").strip()
                take_id = (row["ID_video"] or "").strip()
                if view == "front":
                    counts["front_clip_count"] += 1
                if view not in {"front", "left", "right"}:
                    anomalies.append({"file": path.name, "line": line, "issue": "unexpected view"})
                if scene not in {"lab", "real"}:
                    anomalies.append({"file": path.name, "line": line, "issue": "unexpected scene"})
                if not video or not sentence_id or not take_id:
                    anomalies.append({"file": path.name, "line": line, "issue": "missing key ID/path"})
                if video in paths_seen:
                    counts["duplicate_video_paths"] += 1
                paths_seen.add(video)
                by_view[view] += 1
                by_scene[scene] += 1
                by_group[group] += 1
                by_category[category] += 1
                take_key = (scene, group, take_id)
                takes.add(take_key)
                take_views[take_key].add(view)
                sentence_ids.add(sentence_id)
                try:
                    glosses = tokenize_gloss(row["Sign_sentence"] or "")
                except ValueError as exc:
                    anomalies.append({"file": path.name, "line": line, "issue": str(exc)})
                    continue
                token_frequency.update(glosses)
                if view == "front":
                    front_token_frequency.update(glosses)
                length_distribution[len(glosses)] += 1
                sequence = tuple(glosses)
                gloss_sequences.add(sequence)
                sentence_glosses[sentence_id].add(sequence)

    counts["take_count"] = len(takes)
    counts["sentence_id_count"] = len(sentence_ids)
    counts["distinct_gloss_sequence_count"] = len(gloss_sequences)
    counts["gloss_vocabulary_size"] = len(token_frequency)
    counts["gloss_token_occurrences"] = sum(token_frequency.values())
    counts["gloss_frequency_lt_5"] = sum(v < 5 for v in token_frequency.values())
    counts["gloss_frequency_eq_1"] = sum(v == 1 for v in token_frequency.values())
    counts["front_gloss_frequency_eq_1"] = sum(v == 1 for v in front_token_frequency.values())
    counts["front_gloss_frequency_lt_5"] = sum(v < 5 for v in front_token_frequency.values())
    counts["takes_without_three_views"] = sum(len(views) != 3 for views in take_views.values())
    counts["sentence_ids_with_multiple_gloss_sequences"] = sum(
        len(sequences) > 1 for sequences in sentence_glosses.values()
    )
    result = dict(counts)
    result.update({
        "mean_glosses_per_clip": (counts["gloss_token_occurrences"] / counts["clip_count"]
                                  if counts["clip_count"] else None),
        "by_view": dict(sorted(by_view.items())),
        "by_scene": dict(sorted(by_scene.items())),
        "by_group": dict(sorted(by_group.items())),
        "by_category": dict(sorted(by_category.items())),
        "gloss_length_distribution": dict(sorted(length_distribution.items())),
        "gloss_frequency": dict(token_frequency.most_common()),
        "front_gloss_frequency": dict(front_token_frequency.most_common()),
        "anomalies": anomalies,
        "scope": "full published label CSV metadata, not verified keypoint tensor rows",
        "unmeasured": ["fps", "frame_lengths", "missing_keypoints", "missing_confidence",
                       "NaN", "Inf", "metadata_tensor_consistency", "signer_identity"],
    })
    return result


def audit_vocabulary_files(paths: list[Path], dataset_paths: list[Path]) -> dict:
    dataset_labels = defaultdict(set)
    for path in dataset_paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                dataset_labels[(row["scene"], row["ID_sentence"])].add(row["Sign_sentence"].strip())
    counts = Counter()
    mismatch_examples = []
    for path in paths:
        scene = "lab" if "lab" in path.stem else "real"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"ID_sentence", "Sign_sentence"}.issubset(reader.fieldnames or []):
                raise ValueError(f"missing vocabulary fields in {path}")
            for row in reader:
                counts[f"rows_{scene}"] += 1
                if row.get("mismatch_flag", "").strip().lower() == "true":
                    counts["mismatch_flag_true"] += 1
                key = (scene, row["ID_sentence"])
                if key not in dataset_labels:
                    counts["id_absent_from_dataset_csv"] += 1
                elif row["Sign_sentence"].strip() not in dataset_labels[key]:
                    counts["gloss_mismatch_with_dataset_csv"] += 1
                    if len(mismatch_examples) < 10:
                        mismatch_examples.append({"scene": scene, "ID_sentence": row["ID_sentence"]})
    return {**counts, "mismatch_examples": mismatch_examples}


def write_reports(result: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_statistics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output / "gloss_frequency.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gloss", "clip_occurrences"])
        writer.writerows(result["gloss_frequency"].items())
    summary = f"""# TriViS metadata audit

Nguồn: bốn CSV nhãn công khai tại revision ghi trong `data/raw/SOURCE_MANIFEST.json`.
Thống kê dưới đây từ **hai Dataset_full CSV**, gồm mọi view; không xác nhận keypoint Parquet.

| Chỉ số | Giá trị |
|---|---:|
| Hàng clip | {result['clip_count']:,} |
| Clip Front | {result['front_clip_count']:,} |
| Lượt quay theo (scene, group, ID_video) | {result['take_count']:,} |
| ID câu | {result['sentence_id_count']:,} |
| Chuỗi gloss khác nhau | {result['distinct_gloss_sequence_count']:,} |
| Gloss duy nhất | {result['gloss_vocabulary_size']:,} |
| Gloss tokens tính trên mọi clip | {result['gloss_token_occurrences']:,} |
| Gloss trung bình mỗi clip | {result['mean_glosses_per_clip']:.2f} |
| Gloss tần suất <5 clip | {result['gloss_frequency_lt_5']:,} |
| Gloss đúng 1 clip | {result['gloss_frequency_eq_1']:,} |
| Gloss đúng 1 Front clip | {result['front_gloss_frequency_eq_1']:,} |
| Gloss dưới 5 Front clips | {result['front_gloss_frequency_lt_5']:,} |
| Take thiếu 3 view | {result['takes_without_three_views']:,} |
| Video path trùng | {result.get('duplicate_video_paths', 0):,} |
| ID câu có nhiều chuỗi gloss | {result['sentence_ids_with_multiple_gloss_sequences']:,} |
| Dòng annotation có cờ bất thường | {len(result['anomalies']):,} |
| Hàng Vocabulary lab / real | {result['vocabulary_csv']['rows_lab']:,} / {result['vocabulary_csv']['rows_real']:,} |
| Vocabulary gloss khác Dataset gloss | {result['vocabulary_csv'].get('gloss_mismatch_with_dataset_csv', 0):,} |

Phân bố scene: `{result['by_scene']}`. Phân bố view: `{result['by_view']}`.

`Sign_sentence` được tách bằng ký tự `|`, giữ gloss nhiều từ nguyên vẹn.
Các phép kiểm FPS, frame, confidence, NaN/Inf và tensor/metadata chưa thể đo khi chưa có quyền tải Parquet.
Tần suất gloss đang tính trên hàng clip gồm 3 view; không diễn giải thành số ví dụ độc lập.
Các cờ nhiều chuỗi gloss/thiếu view là đối tượng cần rà, không tự động sửa nhãn hoặc loại clip.
"""
    (output / "dataset_audit.md").write_text(summary, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-dir", type=Path, default=ROOT / "data/raw/labels")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    paths = [args.label_dir / name for name in DATASET_FILES]
    for path in paths:
        if not path.is_file():
            parser.error(f"missing label CSV: {path}")
    result = audit_files(paths)
    vocab_paths = [args.label_dir / name for name in VOCAB_FILES]
    if not all(path.is_file() for path in vocab_paths):
        parser.error("missing Vocabulary_full CSV")
    result["vocabulary_csv"] = audit_vocabulary_files(vocab_paths, paths)
    write_reports(result, args.output_dir)
    print(json.dumps({key: result[key] for key in (
        "clip_count", "front_clip_count", "take_count", "sentence_id_count",
        "gloss_vocabulary_size", "gloss_token_occurrences", "takes_without_three_views",
    )}, ensure_ascii=False))


if __name__ == "__main__":
    main()
