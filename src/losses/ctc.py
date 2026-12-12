"""Strict CTC validation; never hide invalid alignments with zero_infinity."""
from __future__ import annotations
import torch
from torch import nn


def ctc_loss(logits: torch.Tensor, targets: torch.Tensor,
             input_lengths: torch.Tensor, target_lengths: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or input_lengths.numel() != logits.shape[0]:
        raise ValueError("logits must be [B,T,C] with B input lengths")
    if target_lengths.numel() != logits.shape[0] or target_lengths.sum().item() != targets.numel():
        raise ValueError("target length mismatch")
    if bool((input_lengths < 1).any()) or bool((input_lengths > logits.shape[1]).any()):
        raise ValueError("invalid input length")
    if targets.numel() and (bool((targets < 1).any()) or bool((targets >= logits.shape[2]).any())):
        raise ValueError("target IDs must be within 1..V; blank is 0")
    offset = 0
    for t, u in zip(input_lengths.tolist(), target_lengths.tolist()):
        segment = targets[offset:offset + u]
        repeats = int((segment[1:] == segment[:-1]).sum().item()) if u else 0
        if t < u + repeats:
            raise ValueError(f"impossible CTC alignment: T={t}, U={u}, repeats={repeats}")
        offset += u
    log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
    loss = nn.functional.ctc_loss(log_probs, targets, input_lengths, target_lengths,
                                  blank=0, reduction="mean", zero_infinity=False)
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite CTC loss")
    return loss
