import torch

from src.data.dataset import LengthBucketBatchSampler
from src.data.processed import collate


def test_length_bucket_is_deterministic_and_covers_each_sample_once():
    records = [{"frames": length} for length in (5, 19, 4, 18, 6, 21, 3)]
    sampler = LengthBucketBatchSampler(records, batch_size=2, seed=42, epoch=0, window=4)
    batches = list(sampler)
    assert batches == list(LengthBucketBatchSampler(records, 2, 42, 0, 4))
    assert len(batches) == len(sampler)
    assert sorted(index for batch in batches for index in batch) == list(range(len(records)))
    assert all([records[index]["frames"] for index in batch] ==
               sorted(records[index]["frames"] for index in batch) for batch in batches)


def test_collate_dynamic_padding_preserves_lengths():
    items = [{"features": torch.ones(3, 137, 7)},
             {"features": torch.ones(1, 137, 7)}]
    batch = collate(items)
    assert batch["x"].shape == (2, 3, 137, 7)
    assert batch["lengths"].tolist() == [3, 1]
    assert torch.count_nonzero(batch["x"][1, 1:]) == 0
