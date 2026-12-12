"""Rectangular nested Arrow tensors to NumPy without Python float lists."""
from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc


def tensor_from_scalar(scalar):
    if not scalar.is_valid or not (pa.types.is_list(scalar.type) or
                                  pa.types.is_large_list(scalar.type) or
                                  pa.types.is_fixed_size_list(scalar.type)):
        raise ValueError("invalid nested Arrow tensor")
    array = scalar.values
    shape = [len(array)]
    while (pa.types.is_list(array.type) or pa.types.is_large_list(array.type) or
           pa.types.is_fixed_size_list(array.type)):
        if array.null_count or len(array) == 0:
            raise ValueError("null/empty nested tensor dimension")
        sizes = pc.min_max(pc.list_value_length(array)).as_py()
        if sizes["min"] != sizes["max"] or sizes["min"] is None:
            raise ValueError("ragged nested Arrow tensor")
        shape.append(sizes["min"])
        array = pc.list_flatten(array)
    # Primitive float nulls become NaN, matching NumPy's previous float cast;
    # the existing raw137 finite/confidence mask policy handles those points.
    return array.to_numpy(zero_copy_only=False).reshape(shape)
