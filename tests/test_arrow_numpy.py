import numpy as np
import pyarrow as pa
import pytest

from src.data.arrow_numpy import tensor_from_scalar


def test_rectangular_arrow_conversion_matches_python_including_null_float():
    scalar = pa.array([[[[1.5, 0.25, None], [2., 3., 4.]],
                        [[5., 6., 7.], [8., 9., 10.]]]])[0]
    actual = tensor_from_scalar(scalar).astype(np.float32)
    expected = np.asarray(scalar.as_py(), dtype=np.float32)
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="ragged"):
        tensor_from_scalar(pa.array([[[1., 2.], [3.]]])[0])
