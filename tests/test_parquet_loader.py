import json

import pyarrow as pa
import pyarrow.parquet as pq

from src.data.parquet_loader import scan_front_metadata, iter_selected_tensors


def test_front_metadata_and_selected_rows_use_metadata_view(tmp_path):
    def row(key, view):
        point = [[[0.2, 0.3, 0.1]]]
        conf = [[1.0]]
        result = {"key": key, "duration": 1, "fps": 30.0,
                  "metadata": json.dumps({"view": view, "id_sentence": 1, "id_video": 7,
                                           "scene": "lab", "group": "group1", "glosses": ["TÔI"]})}
        for part in ("pose", "face", "left_hand", "right_hand"):
            result[part + "_pts"] = point
            result[part + "_conf"] = conf
        return result
    # Filename is deliberately not used to decide view.
    front_key = "train/misleading_left_name.mp4"
    shard = tmp_path / "mini.parquet"
    pq.write_table(pa.Table.from_pylist([row(front_key, "front"),
                                        row("train/real_front_name.mp4", "left")]), shard)
    whitelist = {front_key: {"view": "front", "ID_sentence": "1", "ID_video": "7",
                             "scene": "lab", "group": "group1", "Sign_sentence": "TÔI",
                             "split": "train"}}
    selected = scan_front_metadata(shard, whitelist)
    assert len(selected) == 1 and selected[0]["key"] == front_key
    assert [key for key, _ in iter_selected_tensors(shard, {front_key})] == [front_key]
