import csv
from pathlib import Path

import pytest

from scripts.audit_dataset import audit_files, tokenize_gloss


def test_gloss_tokens_are_pipe_separated():
    assert tokenize_gloss("NGÀY MAI | TÔI | ĐI | HỌC") == ["NGÀY MAI", "TÔI", "ĐI", "HỌC"]


def test_empty_pipe_segment_is_an_annotation_error():
    with pytest.raises(ValueError, match="empty gloss"):
        tokenize_gloss("TÔI || HỌC")


def test_audit_counts_views_without_confusing_them_with_takes(tmp_path: Path):
    path = tmp_path / "Dataset_full_lab.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "Sentence_video_path", "ID_video", "ID_sentence", "group", "view", "scene",
            "video_belong_id", "Sentence", "Sign_sentence", "Category",
        ])
        writer.writeheader()
        for view in ("front", "left"):
            writer.writerow({
                "Sentence_video_path": f"s1_{view}.mp4", "ID_video": "12",
                "ID_sentence": "7", "group": "group1", "view": view, "scene": "lab",
                "video_belong_id": "12", "Sentence": "Ngày mai tôi đi học",
                "Sign_sentence": "NGÀY MAI | TÔI | ĐI | HỌC", "Category": "Cuộc sống học đường",
            })
    result = audit_files([path])
    assert result["clip_count"] == 2
    assert result["front_clip_count"] == 1
    assert result["take_count"] == 1
    assert result["sentence_id_count"] == 1
    assert result["gloss_token_occurrences"] == 8
    assert result["gloss_vocabulary_size"] == 4
