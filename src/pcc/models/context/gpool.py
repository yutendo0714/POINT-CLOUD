"""Scene-level context (HB-38): the mean of a level's features -> MLP -> added to every node.

Squeeze-and-excitation-like global pooling, additive and zero-initialised (identity at the start of training).
Decoder-computable: at a context site the level's nodes and features are already known to the decoder.
Batch size 1 (as the codec trains and codes one frame at a time): the mean is over all nodes of the level.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GlobalPool(nn.Module):
    def __init__(self, channels: int, hidden: int | None = None):
        super().__init__()
        h = int(hidden or channels)
        self.norm = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(nn.Linear(channels, h), nn.GELU(), nn.Linear(h, channels))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, level=None) -> torch.Tensor:
        g = self.norm(x).float().mean(dim=0, keepdim=True)
        return x + self.mlp(g).to(x.dtype)
