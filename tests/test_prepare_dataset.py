import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.prepare_dataset import POINT_COLUMNS, convert_rows


def test_converter_selects_only_whitelisted_front_and_resumes(tmp_path):
    def source_row(key, view):
        row = {"key": key, "metadata": json.dumps({"view": view, "id_sentence": 1,
                                                      "scene": "lab", "group": "group1",
                                                      "glosses": ["TÔI", "ĐI"]}),
               "duration": 3, "fps": 30.0}
        for part, n in (("pose", 33), ("face", 478), ("left_hand", 21), ("right_hand", 21)):
            row[part + "_pts"] = np.ones((3, n, 3), dtype="float32").tolist()
            row[part + "_conf"] = np.ones((3, n), dtype="float32").tolist()
        row["pose_pts"][0][11][0] = 0.4
        row["pose_pts"][0][12][0] = 0.6
        return row
    front = "train/example_front.mp4"
    shard = tmp_path / "mini.parquet"
    pq.write_table(pa.Table.from_pylist([source_row(front, "front"),
                                        source_row("train/example_left.mp4", "left")]), shard)
    expected = {front: {"ID_sentence": "1", "scene": "lab", "group": "group1",
                        "Sign_sentence": "TÔI | ĐI", "split": "train"}}
    output = tmp_path / "processed"
    manifest = output / "manifest.jsonl"
    first = convert_rows(shard, expected, output, manifest)
    second = convert_rows(shard, expected, output, manifest)
    assert first == {"seen_whitelist": 1, "written": 1, "resumed": 0}
    assert second == {"seen_whitelist": 1, "written": 0, "resumed": 1}
    record = json.loads(manifest.read_text(encoding="utf-8"))
    with np.load(output / record["relative_path"]) as array:
        assert array["features"].shape == (3, 137, 7)
