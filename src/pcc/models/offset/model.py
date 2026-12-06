"""SparsePCGC's post-decoding offset network (upstream models/model_offset.py + models/resnet.py) in TorchSparse.

Upstream (MinkowskiEngine), OffsetModel(channels=128, kernel_size=5, block_layers=3):
  offset_decoder.block = [Conv(1->C, k), ReLU, ResNetBlock(3 x InceptionResNet(C, k), outer skip), Conv(C->C, k)]
  offset_decoder.fc    = [Conv1(C->C), ReLU, Conv1(C->C), ReLU, Conv1(C->3)]
It sees only the decoded occupancy on the quantised grid (all-ones features, as SparsePCGC's decoder hands it)
and predicts each voxel's mean position inside the voxel in voxel units; the refined point is (q + offset) * posQ.
Being made of sparse convolutions only, it is translation-equivariant: it applies to any codec's decoded grid.

Parameter names mirror upstream, so load_official_offset() maps the official ME checkpoint by name (ME stores
1x1x1 kernels as (in, out) like TorchSparse, biases as (1, out)). Odd kernels use the same offset order in both
libraries (TorchSparse keeps ME's layout); the port is checked numerically against the ME model.

HB-33: optional context modules (e.g. GFA-3D) after the first convolution ("first") and/or after the ResNet
block ("resnet"); zero-initialised residuals, so an untrained context module leaves the network unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchsparse.nn as spnn
from torchsparse import SparseTensor


def _like(x: SparseTensor, feats: torch.Tensor) -> SparseTensor:
    """New tensor on x's coordinates (and kernel-map caches) with other features."""
    y = SparseTensor(coords=x.coords, feats=feats, stride=x.stride, spatial_range=x.spatial_range)
    y._caches = x._caches
    return y


class InceptionResNet(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        c2 = channels // 2
        self.conv0_0 = spnn.Conv3d(channels, c2, kernel_size, bias=True)
        self.conv0_1 = spnn.Conv3d(c2, c2, kernel_size, bias=True)
        self.conv1_0 = spnn.Conv3d(channels, c2, 1, bias=True)
        self.conv1_1 = spnn.Conv3d(c2, c2, kernel_size, bias=True)
        self.conv1_2 = spnn.Conv3d(c2, c2, 1, bias=True)
        self.relu = spnn.ReLU(True)

    def forward(self, x: SparseTensor) -> SparseTensor:
        out0 = self.conv0_1(self.relu(self.conv0_0(x)))
        out1 = self.conv1_2(self.relu(self.conv1_1(self.relu(self.conv1_0(x)))))
        return _like(x, torch.cat([out0.feats, out1.feats], dim=1) + x.feats)


class ResNetBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, block_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([InceptionResNet(channels, kernel_size) for _ in range(block_layers)])

    def forward(self, x: SparseTensor) -> SparseTensor:
        out = x
        for layer in self.layers:
            out = layer(out)
        if len(self.layers) > 1:
            out = _like(out, out.feats + x.feats)
        return out


class OffsetDecoder(nn.Module):
    def __init__(self, in_channels: int = 1, channels: int = 128, out_channels: int = 3, kernel_size: int = 3,
                 block_layers: int = 3):
        super().__init__()
        self.block = nn.Sequential(
            spnn.Conv3d(in_channels, channels, kernel_size, bias=True), spnn.ReLU(True),
            ResNetBlock(channels, kernel_size, block_layers),
            spnn.Conv3d(channels, channels, kernel_size, bias=True))
        self.fc = nn.Sequential(
            spnn.Conv3d(channels, channels, 1, bias=True), spnn.ReLU(True),
            spnn.Conv3d(channels, channels, 1, bias=True), spnn.ReLU(True),
            spnn.Conv3d(channels, out_channels, 1, bias=True))


class OffsetNet(nn.Module):
    """Upstream OffsetModel (as used at test time: kernel_size=5) with optional context hooks."""

    def __init__(self, channels: int = 128, kernel_size: int = 5, block_layers: int = 3,
                 ctx_builder=None, ctx_where: tuple | list = ()):
        super().__init__()
        self.offset_decoder = OffsetDecoder(1, channels, 3, kernel_size, block_layers)
        unknown = set(ctx_where) - {"first", "resnet"}
        if unknown:
            raise ValueError(f"unknown offset-net context sites {unknown}; use 'first' / 'resnet'")
        self.ctx_first = ctx_builder(channels) if ctx_builder and "first" in ctx_where else None
        self.ctx_resnet = ctx_builder(channels) if ctx_builder and "resnet" in ctx_where else None

    def forward(self, bxyz: torch.Tensor, level=None) -> torch.Tensor:
        """bxyz: (N, 4) int32 [batch, x, y, z] decoded voxels -> (N, 3) offsets in voxel units (same order)."""
        x = SparseTensor(coords=bxyz, feats=torch.ones((bxyz.shape[0], 1), device=bxyz.device))
        b = self.offset_decoder.block
        x = b[1](b[0](x))
        if self.ctx_first is not None:
            x.feats = self.ctx_first(x.feats, level)
        x = b[2](x)
        if self.ctx_resnet is not None:
            x.feats = self.ctx_resnet(x.feats, level)
        x = b[3](x)
        return self.offset_decoder.fc(x).feats

    @torch.no_grad()
    def refine(self, q: torch.Tensor, posq: float, level=None) -> torch.Tensor:
        """q: (N, 3) int voxel coordinates on a posQ grid -> (N, 3) refined positions (q + offset) * posQ."""
        bxyz = torch.cat([torch.zeros_like(q[:, :1]), q], dim=1).int()
        return (q.float() + self.forward(bxyz, level).float()) * posq


def load_official_offset(model: OffsetNet, path: str) -> None:
    """Official SparsePCGC offset checkpoint (MinkowskiEngine) -> this port (names equal, shapes reshaped)."""
    sd = torch.load(path, map_location="cpu")["model"]
    own = model.state_dict()
    for k, v in sd.items():
        if k not in own:
            raise KeyError(f"unexpected key in the official checkpoint: {k}")
        own[k] = v.reshape(own[k].shape).to(own[k].dtype)
    missing = [k for k in own if k not in sd and not k.startswith("ctx_")]
    if missing:
        raise KeyError(f"official checkpoint lacks {missing[:4]}")
    model.load_state_dict(own)
