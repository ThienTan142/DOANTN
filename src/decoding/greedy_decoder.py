"""CTC collapse: adjacent repeats merge before blank removal."""
from __future__ import annotations
import torch


def greedy_decode(logits: torch.Tensor, lengths: torch.Tensor) -> list[list[int]]:
    if logits.ndim != 3 or lengths.numel() != logits.shape[0]:
        raise ValueError("expected logits [B,T,C]")
    result = []
    ids = logits.argmax(dim=-1).detach().cpu()
    for row, length in zip(ids, lengths.tolist()):
        prev = -1
        tokens = []
        for value in row[:length].tolist():
            if value != prev and value != 0:
                tokens.append(value)
            prev = value
        result.append(tokens)
    return result
