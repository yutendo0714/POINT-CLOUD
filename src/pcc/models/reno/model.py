"""RENO (You et al., CVPR 2025; github NJUVISION/RENO @ 973ba2d) re-implemented with context-module hooks.

Per level pair (parent d -> child d+1), exactly as upstream network.py:
  parent occupancy code -> embedding(256) -> prior sparse-conv net (parent coords)
  -> replicate to the children + octant embedding -> target sparse-conv net (child coords)
  -> stage 1: Q1 = O & 0xF from the child features; stage 2: Q2 = O >> 4 from features + emb(Q1).
Levels are built with the Morton-order-preserving hierarchy shared with ELiC (same coordinate/code sets as
upstream FOG; per-node bits are order-invariant). As upstream, coding starts at the finest level with fewer
than `min_points` nodes (coarser structure is sent raw), and there is no cross-level feature propagation.

Context hooks (decoder-known LevelInfo of the child level): s0 before the Q1 head, s1 before the Q2 head.
Parameter names match upstream, so official checkpoints load with load_official_reno().
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchsparse import SparseTensor
from torchsparse import nn as spnn

from pcc.models.elic import ELiC, LevelInfo
from pcc.models.elic import morton as mt
from pcc.models.elic.layers import ResNetV1 as ResNet  # identical to upstream kit.nn.ResNet (conv0, conv1, relu)


class TargetEmbedding(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.target_res_embedding = nn.Embedding(8, channels)

    def forward(self, x_up_F: torch.Tensor, x_up_C: torch.Tensor) -> torch.Tensor:
        d = x_up_C[:, 1:] % 2
        return x_up_F + self.target_res_embedding((d[:, 0] + d[:, 1] * 2 + d[:, 2] * 4).int())


def _bits(prob: torch.Tensor, sym: torch.Tensor) -> torch.Tensor:
    p = prob.gather(1, sym.view(-1, 1).long()).squeeze(1)
    return torch.clamp(-1.0 * torch.log2(p + 1e-10), 0, 50)


class RENO(nn.Module):
    def __init__(self, channels: int = 32, kernel_size: int = 3, ctx_builder=None, ctx_min_bitdepth: int = 99,
                 min_points: int = 64):
        super().__init__()
        C, k = channels, kernel_size
        self.channels, self.min_points, self.ctx_min_bitdepth = C, min_points, ctx_min_bitdepth
        self.prior_embedding = nn.Embedding(256, C)
        self.prior_resnet = nn.Sequential(spnn.Conv3d(C, C, k), spnn.ReLU(True), ResNet(C, k), ResNet(C, k))
        self.target_embedding = TargetEmbedding(C)
        self.target_resnet = nn.Sequential(spnn.Conv3d(C, C, k), spnn.ReLU(True), ResNet(C, k), ResNet(C, k))
        self.pred_head_s0 = nn.Sequential(nn.Linear(C, C), nn.ReLU(True), nn.Linear(C, 16), nn.Softmax(dim=-1))
        self.pred_head_s1_emb = nn.Embedding(16, C)
        self.pred_head_s1 = nn.Sequential(nn.Linear(C, C), nn.ReLU(True), nn.Linear(C, 16), nn.Softmax(dim=-1))
        self.ctx_s0 = self.ctx_s1 = None
        if ctx_builder is not None:
            self.ctx_s0, self.ctx_s1, s2 = ctx_builder(C)
            if s2 is not None:
                raise ValueError("RENO has no cross-level feature propagation: site s2 is not available")

    def forward(self, bxyz: torch.Tensor, posq: float | None = None, return_details: bool = False) -> dict:
        n_in = bxyz.shape[0]
        levels = ELiC.build_hierarchy(bxyz)  # coarsest (bit depth 2) first, Morton order
        B = 2 + len(levels)
        start = max([i for i, (c, _) in enumerate(levels) if c.shape[0] < self.min_points], default=0)
        total = bxyz.new_zeros((), dtype=torch.float32)
        details, parent_bits = [], None
        for i in range(start, len(levels) - 1):
            (x_C, x_O), (up_C, up_O) = levels[i], levels[i + 1]
            b = 2 + i + 1  # bit depth of the child level whose codes are predicted
            x = SparseTensor(coords=x_C, feats=self.prior_embedding(x_O.long()).view(-1, self.channels))
            x = self.prior_resnet(x)
            up_F = self.target_embedding(mt.upscale_feature(x_O, x.feats), up_C)
            x_up = self.target_resnet(SparseTensor(coords=up_C, feats=up_F))
            level = None
            if b >= self.ctx_min_bitdepth:
                level = LevelInfo(coords=up_C[:, 1:], bitdepth=b, total_bitdepth=B, posq=posq, parent_bits=parent_bits)
            s0, s1 = up_O & 0xF, up_O >> 4
            f0 = x_up.feats if (self.ctx_s0 is None or level is None) else self.ctx_s0(x_up.feats, level)
            f1 = f0 + self.pred_head_s1_emb(s0.long())
            if self.ctx_s1 is not None and level is not None:
                f1 = self.ctx_s1(f1, level)
            bits0, bits1 = _bits(self.pred_head_s0(f0), s0), _bits(self.pred_head_s1(f1), s1)
            total = total + bits0.sum() + bits1.sum()
            nb = (bits0 + bits1).detach()
            if return_details:
                details.append(dict(bitdepth=b, coords=up_C[:, 1:], occ=up_O, bits_s0=bits0.detach(),
                                    bits_s1=bits1.detach(), parent_bits=parent_bits))
            parent_bits = mt.upscale_feature(up_O, nb[:, None]).squeeze(1)
        out = dict(bits=total, n_points=n_in, bpp=total / n_in, total_bitdepth=B)
        if return_details:
            out["levels"] = details
        return out


def load_official_reno(model: RENO, path: str, map_location="cpu") -> None:
    sd = torch.load(path, map_location=map_location)
    sd = {k: v for k, v in sd.items() if not k.startswith(("fog.", "fcg."))}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("ctx_s")]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
