import csv
import json
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.audit_dataset import tokenize_gloss
from scripts.audit_encoding import issues_in, mojibake_candidate, strict_csv, unique_pairs, vocab_audit
from scripts.compress_dataset import process_shard
from scripts.prepare_dataset import load_whitelist
from scripts.repair_encoding import corrected_copy, normalize_value
from src.data.csv_io import annotation_rows
from src.data.label_integrity import require_encoding_integrity


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_utf8_csv_quotes_multiword_and_bom(tmp_path, encoding):
    path = tmp_path / "labels.csv"
    with path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Sign_sentence", "Sentence"])
        writer.writerow(['TÔI| NGÀY MAI |nói, "chào"', 'Một câu, có "ngoặc"'])
    row = next(annotation_rows(path, {"Sign_sentence"}))
    assert tokenize_gloss(row["Sign_sentence"]) == ["TÔI", "NGÀY MAI", 'nói, "chào"']
    assert strict_csv(path)[1][0][1] == 'Một câu, có "ngoặc"'


def test_invalid_bytes_and_malformed_columns_are_not_silenced(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_bytes(b"gloss\n\xff\n")
    with pytest.raises(UnicodeDecodeError):
        strict_csv(path)
    path.write_text("a,b\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        list(annotation_rows(path, {"a"}))
    with pytest.raises(ValueError, match="columns"):
        strict_csv(path)
    path.write_text('a,b\n"unfinished,quote\n', encoding="utf-8")
    with pytest.raises(csv.Error):
        strict_csv(path)


def test_mojibake_needs_verified_evidence_and_nfc_is_idempotent():
    broken = "Tôi".encode("utf-8").decode("latin1")
    assert mojibake_candidate(broken) == "Tôi"
    with pytest.raises(ValueError, match="evidence"):
        normalize_value(broken)
    assert normalize_value(broken, verified_replacement="Tôi") == "Tôi"
    decomposed = unicodedata.normalize("NFD", "nhận")
    assert "non_nfc" in issues_in(decomposed)
    assert normalize_value(normalize_value(decomposed)) == "nhận"
    assert tokenize_gloss(f"TÔI | {decomposed} | NGÀY MAI") == ["TÔI", "nhận", "NGÀY MAI"]
    assert "replacement_character" in issues_in("a\ufffd")
    assert "unusual_control" in issues_in("a\x00")


def test_corrected_copy_preserves_source_and_excel_roundtrip(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("Sign_sentence,Sentence\n" + unicodedata.normalize("NFD", "nhận") + ", câu\n",
                      encoding="utf-8")
    original = source.read_bytes()
    output = tmp_path / "excel.csv"
    record = corrected_copy(source, output, excel=True)
    assert source.read_bytes() == original
    assert output.read_bytes().startswith(b"\xef\xbb\xbf")
    assert strict_csv(output)[1] == [["nhận", "câu"]]
    assert record["changed_rows"] == 1
    with pytest.raises(FileExistsError):
        corrected_copy(source, source)


def test_vocabulary_roundtrip_blank_and_train_only(tmp_path):
    vocab = tmp_path / "vocabulary.json"
    for name, label in (("train", "TÔI|NGÀY MAI"), ("validation", "TÔI|BẠN")):
        (tmp_path / f"{name}.csv").write_text("Sign_sentence\n" + label + "\n", encoding="utf-8")
    vocab.write_text(json.dumps({"blank_id": 0, "gloss_to_id": {"NGÀY MAI": 1, "TÔI": 2}}), encoding="utf-8")
    result = vocab_audit(tmp_path, vocab)
    assert result["before"]["validation_oov_token_rate"] == 0.5
    assert result["before"] == result["after_nfc"]
    for invalid in ({"blank_id": 0, "gloss_to_id": {"TÔI": 0}},
                    {"blank_id": 1, "gloss_to_id": {"TÔI": 1}},
                    {"blank_id": 0, "gloss_to_id": {"TÔI": 1, "BẠN": 1}}):
        vocab.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            vocab_audit(tmp_path, vocab)
    with pytest.raises(ValueError, match="duplicate JSON"):
        json.loads('{"x":1,"x":2}', object_pairs_hook=unique_pairs)


def test_split_bom_maps_stable_id_and_blocks_cross_split_duplicate(tmp_path):
    text = "Sentence_video_path,Sign_sentence,ID_sentence,ID_video,scene,group,view\nx.mp4,TÔI,1,1,lab,g,front\n"
    (tmp_path / "train.csv").write_text(text, encoding="utf-8-sig")
    (tmp_path / "validation.csv").write_text(text.splitlines()[0] + "\n", encoding="utf-8")
    assert load_whitelist(tmp_path)["train/x.mp4"]["Sign_sentence"] == "TÔI"
    (tmp_path / "validation.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        load_whitelist(tmp_path)


def test_resume_after_equivalent_nfc_annotation_preserves_tensor(tmp_path):
    label = unicodedata.normalize("NFD", "TÔI")
    row = {"key": "train/x.mp4", "duration": 3, "fps": 30.0,
           "metadata": json.dumps({"view": "front", "id_sentence": 1, "id_video": 1,
                                    "scene": "lab", "group": "g", "glosses": [label]})}
    for part, count in (("pose", 33), ("face", 478), ("left_hand", 21), ("right_hand", 21)):
        row[part + "_pts"] = np.ones((3, count, 3), np.float32).tolist()
        row[part + "_conf"] = np.ones((3, count), np.float32).tolist()
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([row]), source)
    whitelist = {row["key"]: {"view": "front", "ID_sentence": "1", "ID_video": "1",
                             "scene": "lab", "group": "g", "Sign_sentence": label, "split": "train"}}
    output = tmp_path / "compact"
    process_shard(source, whitelist, output)
    data = output / "shards/source.float32.npy"
    saved = data.read_bytes()
    whitelist[row["key"]]["Sign_sentence"] = "TÔI"
    assert process_shard(source, whitelist, output)["status"] == "resumed_complete"
    assert data.read_bytes() == saved
    whitelist[row["key"]]["Sign_sentence"] = "BẠN"
    with pytest.raises(ValueError, match="gloss mismatch"):
        process_shard(source, whitelist, output)


def test_label_change_invalidates_encoding_gate_without_deleting_data(tmp_path):
    import hashlib
    (tmp_path / "reports").mkdir()
    label = tmp_path / "train.csv"
    label.write_text("Sign_sentence\nTÔI\n", encoding="utf-8")
    gate = tmp_path / "reports/encoding_gate.json"
    gate.write_text(json.dumps({"status": "PASS", "inputs": {
        "train.csv": hashlib.sha256(label.read_bytes()).hexdigest()}}))
    require_encoding_integrity(tmp_path)
    label.write_text("Sign_sentence\nBẠN\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="identity changed"):
        require_encoding_integrity(tmp_path)
    assert label.is_file()


def test_controller_child_output_uses_utf8_despite_windows_locale(tmp_path, monkeypatch, capsys):
    from scripts import autonomous_runner as controller
    (tmp_path / "vietnamese_output.py").write_text('print("nhận | NGÀY MAI")\n', encoding="utf-8")
    monkeypatch.setattr(controller, "ROOT", tmp_path)
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    controller._run_module("vietnamese_output")
    assert "nhận | NGÀY MAI" in capsys.readouterr().out
