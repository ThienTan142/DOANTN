import pytest
import torch

from src.models import build_model
from src.losses.ctc import ctc_loss
from src.decoding.greedy_decoder import greedy_decode
from src.decoding.beam_search import prefix_beam_decode
from src.metrics.wer import corpus_wer


def test_repeated_gloss_needs_blank():
    logits = torch.full((1, 5, 3), -12.0)
    logits[0, torch.arange(5), torch.tensor([1, 1, 0, 1, 2])] = 12.0
    assert greedy_decode(logits, torch.tensor([4])) == [[1, 1]]
    assert prefix_beam_decode(logits[0], 4) == [1, 1]
    assert torch.isfinite(ctc_loss(logits[:, :3], torch.tensor([1, 1]),
                                   torch.tensor([3]), torch.tensor([2])))
    with pytest.raises(ValueError, match="impossible"):
        ctc_loss(logits[:, :2], torch.tensor([1, 1]), torch.tensor([2]), torch.tensor([2]))


def test_blank_target_rejected_and_corpus_wer():
    with pytest.raises(ValueError, match="blank"):
        ctc_loss(torch.zeros(1, 3, 3), torch.tensor([0]), torch.tensor([3]), torch.tensor([1]))
    scores = corpus_wer([([1, 2], [1]), ([3], [4, 5])])
    assert (scores["S"], scores["D"], scores["I"], scores["N"]) == (1, 1, 1, 3)
    assert scores["WER"] == 1.0


@pytest.mark.parametrize("name", ["model1", "model2", "model3"])
def test_model_padding_lengths_backward(name):
    model = build_model(name, 5, dropout=0.0)
    model.train()
    x = torch.randn(2, 4, 137, 7)
    lengths = torch.tensor([4, 2])
    logits, output_lengths = model(x, lengths)
    assert logits.shape == (2, 4, 6)
    assert output_lengths.tolist() == [4, 2]
    loss = ctc_loss(logits, torch.tensor([1, 2, 3]), lengths, torch.tensor([2, 1]))
    loss.backward()
    assert torch.isfinite(model.head.weight.grad).all()
