"""AnyPcc's UCM context model with the acquisition-graph priors of this project (2026-12-10).

AnyPcc (CVPR 2026, https://github.com/Wangkkklll/AnyPcc, third_party/AnyPcc pinned) is the strongest official baseline
on our test protocol (EXP-0170: -7.9% BD vs the official ELiC) and wins at posQ 64, where our octree side (ELiC A +
cone + ray, EXP-0175) is 7% above it. The laser-cone prior gave A -17 / -14 / -6% (EXP-0164); this module puts the same
prior into AnyPcc - the official implementation as the base of the octree-side graph idea (the user's direction,
2026-12-08).

UCMCone subclasses upstream's UCM_Context_Model (unchanged, imported from the submodule) and re-implements forward() with
one addition: after the next level's node features are built (x_up, the nodes whose 8-child occupancy is predicted),
cone features of those nodes (pcc.models.context.cone.cone_features: the heights of the two nearest laser cones above
each child centre, side information = the scan's motion + 64 cones) go through a small MLP added to the features
(zero-initialised last layer: with the official weights the model starts exactly as upstream). Only nodes of at most
`max_node_mm` (128 mm, as b >= 11 on ELiC). Without `sensor` (or cone=False) forward() equals upstream's.

prev ("raw" / "render" / "both", HB-133 / HB-143, inter coding): the previous-scan prior's 17 features (pcc.models.context.prev,
counts of the cue voxels in each child, in each child's 3^3 cells and in the node's 26 neighbours) through a second
zero-initialised MLP, on nodes from twice the previous decode's voxel (sensor["prev_q"], default posq) up to
`max_prev_mm` (512 mm). The cue: "raw" = the decoded previous scan moved by the pose (EXP-0178's cue), "render" = the
previous scan's acquisition graph cut by this scan's cones (pcc.models.context.render), "both" = the two feature sets
side by side (34; the first pass found them complementary: posQ 64, two finest levels, -4 / -11% each, -5.7 / -14.7%
together, against a crude intra context).

The forward below is adapted from upstream src/model.py, under its license:

  MIT License
  Copyright (c) 2025 Kangli Wang
  Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
  documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
  rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
  persons to whom the Software is furnished to do so, subject to the following conditions:
  The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
  Software.
  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
  WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
  COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
  OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchsparse import SparseTensor

_SRC = Path(__file__).resolve().parents[3] / "third_party" / "AnyPcc" / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from kit.op import z_order_sort  # noqa: E402  (upstream, unchanged)
from model import UCM_Context_Model  # noqa: E402  (upstream, unchanged)

from pcc.models.context.cone import cone_features  # noqa: E402
from pcc.models.context.prev import N_FEAT as PREV_FEAT, prev_features  # noqa: E402


# HB-142: child bit b = x + 2y + 4z (upstream FCG). Per split class, the children of the near half (bits 0-3 of s0, in
# order) and of the far half (s1): +x = sensor on the -x side of the node (near = x 0), -x (near = x 1), +y, -y.
_NEAR_FAR = {
    0: ([0, 2, 4, 6], [1, 3, 5, 7]),
    1: ([1, 3, 5, 7], [0, 2, 4, 6]),
    2: ([0, 1, 4, 5], [2, 3, 6, 7]),
    3: ([2, 3, 6, 7], [0, 1, 4, 5]),
}
_PERM = torch.tensor([nf[0] + nf[1] for _, nf in sorted(_NEAR_FAR.items())], dtype=torch.long)   # (4, 8)


def split_class(coords: torch.Tensor, scale: int, posq: float) -> torch.Tensor:
    """(N,) the split class of the nodes at integer coords (`scale` finest voxels per edge): the dominant horizontal
    axis of the node centre seen from the sensor (our grid: the sensor at 131072 mm) and the side."""
    cen = (coords.double() * scale + scale / 2.0) * posq - 131072.0
    ax_x = cen[:, 0].abs() >= cen[:, 1].abs()
    return torch.where(ax_x, torch.where(cen[:, 0] >= 0, 0, 1), torch.where(cen[:, 1] >= 0, 2, 3)).long()


def sensor_split(occ: torch.Tensor, cls: torch.Tensor):
    """(s0, s1): the 4-bit codes of the near-half and far-half children (occ (N, 1) 8-bit codes, cls (N,))."""
    bits = (occ.long() >> torch.arange(8, device=occ.device)[None, :]) & 1          # (N, 8)
    perm = _PERM.to(occ.device)[cls]                                                  # (N, 8)
    pb = bits.gather(1, perm)
    w = (1 << torch.arange(4, device=occ.device))[None, :]
    return (pb[:, :4] * w).sum(1, keepdim=True), (pb[:, 4:] * w).sum(1, keepdim=True)


def _bits(prob: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return torch.sum(_node_bits(prob, gt))


def _node_bits(prob: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return torch.clamp(-torch.log2(prob.float().gather(1, gt.long()) + 1e-10), 0, 50)[:, 0]


def lat_sensor(sensor: dict, posq: float) -> dict:
    """HB-207: the lattice part (sensor["lat"], metres, this frame) as a raw-cue reference with the identity pose, decoded
    at this posQ; kept in the sensor dict so that its voxels are computed once for all levels."""
    key = ("_lat_sensor", float(posq))
    if key not in sensor:
        sensor[key] = dict(prev=sensor["lat"], T=np.eye(4), prev_q=float(posq), rot=float(sensor.get("rot", 0.0)))
    return sensor[key]


class UCMCone(UCM_Context_Model):
    def __init__(self, channels: int = 64, kernel_size: int = 5, device: str = "cuda", cone: bool = True,
                 n_cones: int = 2, hidden: int = 64, max_node_mm: float = 128.0, prev: str | None = None,
                 max_prev_mm: float = 512.0, split: str = "z", lat: bool = False, max_lat_mm: float = 4096.0):
        # as upstream's coder / compress / decompress / test (2026-12-10: with torchsparse's default
        # "hashmap_on_the_fly" the dyadic downscaling and the child expansion disagreed on our offset grid - 139 vs 135
        # nodes at one level; global setting)
        import torchsparse.nn.functional as TF
        cc = TF.conv_config.get_default_conv_config()
        cc.kmap_mode = "hashmap"
        TF.conv_config.set_global_conv_config(cc)
        super().__init__(channels, kernel_size, device="cpu")
        self.cone = cone
        self.n_cones = n_cones
        self.max_node_mm = max_node_mm
        if cone:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0xC0E + 9 * n_cones)
                self.cone_mlp = nn.Sequential(nn.Linear(9 * n_cones, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                              nn.GELU(), nn.Linear(hidden, channels))
            nn.init.zeros_(self.cone_mlp[-1].weight)
            nn.init.zeros_(self.cone_mlp[-1].bias)
        self.prev = prev
        self.max_prev_mm = max_prev_mm
        # HB-142 (2026-12-11): the two 4-child stages of a node split along the sensor's direction (the near half first,
        # then the far half: one beam returns once, so a surface in the near half shadows the far one) instead of
        # upstream's z (lower half, then upper). The class of the split (+x, -x, +y, -y: the node centre's dominant
        # horizontal axis and side) is decodable from the node's position; its embedding (zero-initialised) tells the
        # heads which children the stages hold.
        self.split = split
        if split == "sensor":
            self.split_emb = nn.Embedding(4, channels)
            nn.init.zeros_(self.split_emb.weight)
        if prev:
            d_prev = 2 * PREV_FEAT if prev == "both" else PREV_FEAT
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x9EE7 + d_prev)
                self.prev_mlp = nn.Sequential(nn.Linear(d_prev, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                              nn.GELU(), nn.Linear(hidden, channels))
            nn.init.zeros_(self.prev_mlp[-1].weight)
            nn.init.zeros_(self.prev_mlp[-1].bias)
        # HB-207 (2026-12-21, EXP-0261-0262's follow-up): the hybrid's lattice part (this frame, decoded before the
        # octree part) as a second reference next to the previous scan - sensor["lat"] (metres, the identity pose, at
        # this posQ), the same 17 raw-cue features through its own zero-initialised MLP, nodes 2 x posQ .. max_lat_mm
        self.lat = bool(lat)
        self.max_lat_mm = max_lat_mm
        if self.lat:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x1A7 + PREV_FEAT)
                self.lat_mlp = nn.Sequential(nn.Linear(PREV_FEAT, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                             nn.GELU(), nn.Linear(hidden, channels))
            nn.init.zeros_(self.lat_mlp[-1].weight)
            nn.init.zeros_(self.lat_mlp[-1].bias)
        self.device = device
        self.to(device)

    def load_upstream(self, path: str):
        sd = torch.load(path, map_location="cpu")
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith(("cone_mlp.", "prev_mlp.", "split_emb.", "lat_mlp."))]
        if bad or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {bad[:5]}, unexpected {list(unexpected)[:5]}")
        return self

    def _group(self, coords, feats, occ, conv0, head0, emb1, conv1, head1, cls=None):
        if cls is None:
            gt_s0 = torch.remainder(occ, 16)
            gt_s1 = torch.div(occ, 16, rounding_mode="floor")
        else:                                            # HB-142: near half, then far half
            gt_s0, gt_s1 = sensor_split(occ, cls)
            feats = feats + self.split_emb(cls).to(feats.dtype)
        sp = SparseTensor(coords=coords, feats=feats)
        prob0 = head0(conv0(sp).feats)
        sp1 = SparseTensor(coords=coords, feats=sp.feats + emb1(gt_s0[:, 0].long()))
        prob1 = head1(conv1(sp1).feats)
        nb = _node_bits(prob0, gt_s0) + _node_bits(prob1, gt_s1)
        if getattr(self, "_collect", None) is not None:   # HB-199 (analysis): the bits of every node with its centre
            self._collect.append(((coords[:, 1:].float() + 0.5) * self._scale, nb.detach()))
        return nb.sum()

    def forward(self, x: SparseTensor, sensor: dict | None = None, posq: float | None = None,
                return_bits: bool = False):
        """x: the scan's voxels (coords [0, x, y, z] on our offset grid, feats ones). Returns bits / voxel (upstream's
        'bpp'), or the total bits with return_bits."""
        N = x.coords.shape[0]
        if x.coords.device != torch.device(self.device):
            x.coords = x.coords.to(self.device)
            x.feats = x.feats.to(self.device)
        data_ls = []
        while True:
            x = self.fog(x)
            data_ls.append((x.coords.clone(), x.feats.clone()))
            if x.coords.shape[0] < 64:
                break
        data_ls = data_ls[::-1]
        L = len(data_ls)
        use_cone = self.cone and sensor is not None and sensor.get("valid", True) and posq is not None
        use_prev = bool(self.prev) and sensor is not None and sensor.get("prev") is not None and posq is not None
        q_prev = float(sensor.get("prev_q") or posq) if use_prev else 0.0
        use_lat = getattr(self, "lat", False) and sensor is not None and sensor.get("lat") is not None and posq is not None
        lat_s = lat_sensor(sensor, posq) if use_lat else None
        total = torch.zeros((), device=self.device)
        for depth in range(L - 1):
            x_C, x_O = data_ls[depth]
            gt_C, gt_O = data_ls[depth + 1]
            gt_C, gt_O = z_order_sort(gt_C, gt_O)
            x_F = self.prior_embedding(x_O.int()).view(-1, self.channels)
            xs = self.prior_resnet(SparseTensor(coords=x_C, feats=x_F))
            up_C, up_F = self.fcg(x_C, x_O, xs.feats)
            up_C, up_F = z_order_sort(up_C, up_F)
            up_F = self.target_embedding(up_F, up_C)
            x_up = self.target_resnet(SparseTensor(coords=up_C, feats=up_F))
            feats = x_up.feats
            scale = 1 << (L - depth - 1)                     # finest voxels per edge of the nodes in up_C / gt_C
            if use_cone and scale * posq <= self.max_node_mm:
                with torch.no_grad():
                    f = cone_features(gt_C[:, 1:], scale, float(posq), sensor, self.n_cones)
                feats = feats + self.cone_mlp(f.to(feats.dtype))
            if use_prev and 2 * q_prev <= scale * posq <= self.max_prev_mm:
                with torch.no_grad():
                    f = torch.cat([prev_features(gt_C[:, 1:], scale, float(posq), sensor, cue=cue)
                                   for cue in (("raw", "render") if self.prev == "both" else (self.prev,))], 1)
                feats = feats + self.prev_mlp(f.to(feats.dtype))
            if use_lat and 2 * posq <= scale * posq <= self.max_lat_mm:
                with torch.no_grad():
                    f = prev_features(gt_C[:, 1:], scale, float(posq), lat_s, cue="raw")
                feats = feats + self.lat_mlp(f.to(feats.dtype))
            self._scale = scale                              # for the per-node collection (_group)
            g1, g2 = self.get_3d_checkerboard_groups(gt_C)
            cls = split_class(gt_C[:, 1:], scale, posq if posq is not None else 1.0) if self.split == "sensor" else None
            c1 = None if cls is None else cls[g1]
            c2 = None if cls is None else cls[g2]
            if g1.sum() > 0:
                total = total + self._group(gt_C[g1], feats[g1], gt_O[g1], self.group1_spatial_conv_s0,
                                            self.group1_pred_head_s0, self.group1_pred_head_s1_emb,
                                            self.group1_spatial_conv_s1, self.group1_pred_head_s1, c1)
            if g2.sum() > 0 and g1.sum() > 0:
                enh = self.aggregate_neighbor_features_efficient(gt_C, feats, g1, g2, gt_O)
                total = total + self._group(gt_C[g2], enh, gt_O[g2], self.group2_spatial_conv_s0,
                                            self.group2_pred_head_s0, self.group2_pred_head_s1_emb,
                                            self.group2_spatial_conv_s1, self.group2_pred_head_s1, c2)
            elif g2.sum() > 0:
                total = total + self._group(gt_C[g2], feats[g2], gt_O[g2], self.group2_spatial_conv_s0,
                                            self.group2_pred_head_s0, self.group2_pred_head_s1_emb,
                                            self.group2_spatial_conv_s1, self.group2_pred_head_s1, c2)
        return total if return_bits else total / N
