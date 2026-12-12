import numpy as np
import pytest

from src.data.keypoints import load_mapping, prepare_sequence


def sample(t=3):
    result = {}
    for source, n in (("left_hand", 21), ("right_hand", 21), ("pose", 33), ("face", 478)):
        result[source + "_pts"] = np.ones((t, n, 3), np.float32)
        result[source + "_conf"] = np.ones((t, n), np.float32)
    result["pose_pts"][:, 11, 0] = 0.4
    result["pose_pts"][:, 12, 0] = 0.6
    return result


def test_mapping_shape_order():
    m = load_mapping()
    assert list(m) == ["left_hand", "right_hand", "body", "face"]
    assert [len(x) for x in m.values()] == [21, 21, 13, 82]


def test_missing_hand_has_zero_motion_and_confidence():
    raw = sample()
    raw["left_hand_conf"][1, 0] = 0
    out = prepare_sequence(raw)
    assert out.shape == (3, 137, 7)
    assert np.all(out[1, 0] == 0)
    assert np.all(out[2, 0, 4:] == 0)
    assert out[2, 1, 3] == 1


def test_nonfinite_and_bad_shape():
    raw = sample()
    raw["face_pts"][0, 0, 0] = np.nan
    assert np.isfinite(prepare_sequence(raw)).all()
    raw["face_pts"] = raw["face_pts"][:, :400]
    with pytest.raises(ValueError):
        prepare_sequence(raw)
