"""Three registered CSLR architectures sharing one spatial implementation."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class PartMLP(nn.Module):
    def __init__(self, points: int, middle: int, output: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(points * 7, middle), nn.LayerNorm(middle),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(middle, output))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(start_dim=2))


class SpatialEncoder(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.left = PartMLP(21, 256, 128, dropout)
        self.right = PartMLP(21, 256, 128, dropout)
        self.body = PartMLP(13, 128, 64, dropout)
        self.face = PartMLP(82, 128, 64, dropout)
        self.fusion = nn.Linear(384, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[2:] != (137, 7):
            raise ValueError("expected [B,T,137,7]")
        a, b, c, d = torch.split(x, [21, 21, 13, 82], dim=2)
        return self.fusion(torch.cat([self.left(a), self.right(b),
                                      self.body(c), self.face(d)], dim=-1))


def time_mask(lengths: torch.Tensor, t: int) -> torch.Tensor:
    if lengths.ndim != 1 or bool((lengths < 1).any()) or bool((lengths > t).any()):
        raise ValueError("invalid sequence lengths")
    return torch.arange(t, device=lengths.device)[None, :] < lengths[:, None]


class MultiScaleTCN(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.branches = nn.ModuleList([nn.Conv1d(256, 128, k, padding=k // 2)
                                       for k in (3, 5, 7)])
        self.projection = nn.Conv1d(384, 256, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = (x * mask[..., None]).transpose(1, 2)
        branches = torch.cat([torch.nn.functional.gelu(layer(z)) for layer in self.branches], dim=1)
        y = (z + self.dropout(self.projection(branches))).transpose(1, 2)
        return y * mask[..., None]


class SinusoidalPosition(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t, d = x.shape[1], x.shape[2]
        pos = torch.arange(t, device=x.device, dtype=x.dtype)[:, None]
        inverse = torch.exp(torch.arange(0, d, 2, device=x.device, dtype=x.dtype) *
                            (-math.log(10000.0) / d))
        pe = torch.zeros((t, d), device=x.device, dtype=x.dtype)
        pe[:, 0::2] = torch.sin(pos * inverse)
        pe[:, 1::2] = torch.cos(pos * inverse[:pe[:, 1::2].shape[1]])
        return x + pe[None]


class FeedForward(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(512, 256), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConformerBlock(nn.Module):
    """Absolute sinusoidal position, pre-normalized MHSA and depthwise convolution."""
    def __init__(self, dropout: float):
        super().__init__()
        self.ff1 = FeedForward(dropout)
        self.attn_norm = nn.LayerNorm(256)
        self.attn = nn.MultiheadAttention(256, 4, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv_norm = nn.LayerNorm(256)
        self.point1 = nn.Conv1d(256, 512, 1)
        self.depth = nn.Conv1d(256, 256, 15, padding=7, groups=256)
        self.point2 = nn.Conv1d(256, 256, 1)
        self.conv_drop = nn.Dropout(dropout)
        self.ff2 = FeedForward(dropout)
        self.final_norm = nn.LayerNorm(256)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = (x + 0.5 * self.ff1(x)) * mask[..., None]
        z = self.attn_norm(x)
        a, _ = self.attn(z, z, z, key_padding_mask=~mask, need_weights=False)
        x = (x + self.attn_drop(a)) * mask[..., None]
        z = self.conv_norm(x).transpose(1, 2)
        z = torch.nn.functional.glu(self.point1(z), dim=1)
        z = torch.nn.functional.gelu(self.depth(z))
        x = (x + self.conv_drop(self.point2(z).transpose(1, 2))) * mask[..., None]
        return self.final_norm((x + 0.5 * self.ff2(x)) * mask[..., None]) * mask[..., None]


class CSLRModel(nn.Module):
    def __init__(self, variant: str, vocabulary_size: int, dropout: float = 0.2):
        super().__init__()
        if variant not in ("model1", "model2", "model3") or vocabulary_size < 1:
            raise ValueError("invalid model variant or vocabulary")
        self.variant = variant
        self.spatial = SpatialEncoder(dropout)
        self.temporal = MultiScaleTCN(dropout) if variant != "model1" else None
        if variant == "model3":
            self.position = SinusoidalPosition()
            self.blocks = nn.ModuleList([ConformerBlock(dropout) for _ in range(4)])
        else:
            self.lstm = nn.LSTM(256, 128, num_layers=2, batch_first=True,
                                bidirectional=True, dropout=dropout)
        self.head = nn.Linear(256, vocabulary_size + 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Packed BiLSTM accepts CPU lengths, while its feature mask must live
        # with x. Preserve the caller's lengths for packing/CTC/decoding.
        mask = time_mask(lengths.to(x.device), x.shape[1])
        z = self.spatial(x) * mask[..., None]
        if self.temporal is not None:
            z = self.temporal(z, mask)
        if self.variant == "model3":
            z = self.position(z) * mask[..., None]
            for block in self.blocks:
                z = block(z, mask)
        else:
            packed = pack_padded_sequence(z, lengths.detach().cpu(), batch_first=True,
                                          enforce_sorted=False)
            z, _ = self.lstm(packed)
            z, _ = pad_packed_sequence(z, batch_first=True, total_length=x.shape[1])
        return self.head(z), lengths


def build_model(variant: str, vocabulary_size: int, dropout: float = 0.2) -> CSLRModel:
    return CSLRModel(variant, vocabulary_size, dropout)
