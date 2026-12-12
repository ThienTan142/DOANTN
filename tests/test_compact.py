import numpy as np

from src.data.compact import materialize_features, select_raw137
from src.data.keypoints import prepare_sequence


def make_sample(t=5):
    rng = np.random.default_rng(42)
    raw = {}
    for part, n in (("left_hand", 21), ("right_hand", 21),
                    ("pose", 33), ("face", 478)):
        raw[f"{part}_pts"] = rng.uniform(0.1, 0.9, (t, n, 3)).astype("float32")
        raw[f"{part}_conf"] = np.ones((t, n), dtype="float32")
    raw["pose_pts"][:, 11, 0] = 0.4
    raw["pose_pts"][:, 12, 0] = 0.6
    raw["left_hand_conf"][2, 5] = 0
    raw["right_hand_pts"][3, 4, 0] = np.nan
    return raw


def test_compact_shape_masks_and_float32_loader_parity():
    raw = make_sample()
    compact = select_raw137(raw)
    assert compact.shape == (5, 137, 4)
    assert np.all(compact[2, 5] == 0)
    assert np.all(compact[3, 21 + 4] == 0)
    features = materialize_features(compact)
    assert features.shape == (5, 137, 7)
    assert np.all(features[3, 21 + 4] == 0)
    assert np.all(features[4, 21 + 4, 4:] == 0)
    np.testing.assert_allclose(features, prepare_sequence(raw), atol=1e-6)


def test_fp16_roundtrip_does_not_create_missing_landmark():
    compact = select_raw137(make_sample())
    restored = compact.astype("float16").astype("float32")
    assert np.array_equal(compact[:, :, 3] > 0, restored[:, :, 3] > 0)
    assert np.isfinite(materialize_features(restored)).all()
