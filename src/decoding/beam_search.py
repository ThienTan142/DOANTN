"""CTC prefix beam search without a language model or reference access."""
from __future__ import annotations
import math
import torch


def _add(a: float, b: float) -> float:
    return math.logaddexp(a, b) if hasattr(math, "logaddexp") else _logaddexp(a, b)


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def prefix_beam_decode(logits: torch.Tensor, length: int, beam_size: int = 10) -> list[int]:
    if logits.ndim != 2 or length < 1 or length > logits.shape[0] or beam_size < 1:
        raise ValueError("invalid beam input")
    log_probs = logits[:length].log_softmax(dim=-1).detach().cpu().tolist()
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}
    for row in log_probs:
        next_beam: dict[tuple[int, ...], tuple[float, float]] = {}

        def put(prefix: tuple[int, ...], blank: float = -math.inf,
                nonblank: float = -math.inf) -> None:
            pb, pn = next_beam.get(prefix, (-math.inf, -math.inf))
            next_beam[prefix] = (_add(pb, blank), _add(pn, nonblank))

        for prefix, (pb, pn) in beam.items():
            put(prefix, blank=_add(pb, pn) + row[0])
            for token in range(1, len(row)):
                if prefix and token == prefix[-1]:
                    put(prefix, nonblank=pn + row[token])
                    put(prefix + (token,), nonblank=pb + row[token])
                else:
                    put(prefix + (token,), nonblank=_add(pb, pn) + row[token])
        beam = dict(sorted(next_beam.items(),
                           key=lambda p: _add(*p[1]), reverse=True)[:beam_size])
    return list(max(beam.items(), key=lambda p: _add(*p[1]))[0])
