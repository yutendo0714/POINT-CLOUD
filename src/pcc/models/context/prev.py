"""Previous-scan prior for the octree's fine levels (HB-133, 2026-12-09): the temporal acquisition graph (L18) as the
octree counterpart of the lattice coder's temporal slots (EXP-0159 / 0162, -2.5..-5%) - inter coding.

Side information per scan: the relative pose T (previous velodyne frame -> this one; 6 numbers - the ground truth on
00-10, the encoder's ICP estimate on 11-21, pcc.lattice.data.rel_pose). The decoder has the previous scan decoded at the
same posQ: its voxel centres, moved by T and by the training augmentation's rotation (the cloud the model sees is the
scan rotated by rot), are requantised to this scan's voxels. For each node of a level: how many distinct previous
voxels fall in each of its 8 children, in each child's 3 x 3 x 3 neighbourhood of child cells (a smoother cue: the
samples move with the car, so at fine cells the previous surface rarely hits the same cell - posQ 16, 16 mm
children: P(present | occupied) 0.016 vs 0.010 empty, 2026-12-09) and in the 26 neighbouring nodes (all log1p) ->
17 features -> MLP -> added to the node features (zero-initialised last layer, own RNG stream: a from-scratch run with the prior
starts every shared weight exactly as the run without it, ADR-0005).

level.cache["sensor"] must carry "prev" ((M, 3) float, the previous scan in metres, its own frame) and "T" (4 x 4);
without them (first scan, no pose) the features are zero.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

OFF_MM = 131072.0
_NB26 = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]


def _pack(c: torch.Tensor) -> torch.Tensor:
    c = c.long()
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def _unpack(k: torch.Tensor) -> torch.Tensor:
    m = (1 << 21) - 1
    return torch.stack([k >> 42, (k >> 21) & m, k & m], 1)


def prev_voxels(sensor: dict, posq: float, device) -> torch.Tensor:
    """The previous scan's voxels in this scan's model frame at posq: (M, 3) int64, distinct; cached in the sensor dict
    (shared by all levels). 1-D unique on packed keys (torch.unique(dim=0) on ~1e5 rows made a training step ~5x slower
    on the GPU, EXP-0178's first start, 2026-12-09)."""
    cache = sensor.setdefault("_prev_vm", {})
    key = (float(posq), str(device))
    if key in cache:
        return cache[key]
    P = torch.as_tensor(sensor["prev"], dtype=torch.float64, device=device)
    v = _unpack(torch.unique(_pack(torch.round((P * 1000.0 + OFF_MM) / posq))))      # the decoded previous scan
    cen = (v.double() * posq - OFF_MM) / 1000.0
    Tm = torch.as_tensor(sensor["T"], dtype=torch.float64, device=device)
    x = cen @ Tm[:3, :3].T + Tm[:3, 3]
    rot = float(sensor.get("rot", 0.0))
    if rot != 0.0:                                                                  # into the frame the model sees
        cr, sr = math.cos(rot), math.sin(rot)
        R = torch.tensor([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64, device=device)
        x = x @ R.T
    vm = torch.round((x * 1000.0 + OFF_MM) / posq).long()
    vm = vm[(vm >= 0).all(1)]
    vm = _unpack(torch.unique(_pack(vm)))                                            # this scan's finest voxels
    cache[key] = vm
    return vm


def _lookup(keys_sorted: torch.Tensor, counts: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    if len(keys_sorted) == 0:
        return torch.zeros(len(q), dtype=torch.float32, device=q.device)
    i = torch.searchsorted(keys_sorted, q).clamp(max=len(keys_sorted) - 1)
    hit = keys_sorted[i] == q
    return torch.where(hit, counts[i].float(), torch.zeros_like(counts[i].float()))


N_FEAT = 17


def prev_features(coords: torch.Tensor, scale: int, posq: float, sensor: dict, cue: str | None = None) -> torch.Tensor:
    """(N, 17) float32 features of the nodes with integer coords `coords` at `scale` finest voxels. cue None: the
    previous scan's voxels (prev_voxels, EXP-0178); "raw" / "render": render.cue_voxels (the previous scan decoded at
    sensor["prev_q"]; "render" = moved onto this scan's cones, HB-143)."""
    dev = coords.device
    N = len(coords)
    out = torch.zeros(N, N_FEAT, dtype=torch.float32, device=dev)
    prev, T = sensor.get("prev"), sensor.get("T")
    half = scale // 2
    if prev is None or T is None or len(prev) == 0 or half < 1:
        return out
    if cue is None:
        vm = prev_voxels(sensor, posq, dev)
    else:
        from pcc.models.context.render import cue_voxels
        vm = cue_voxels(sensor, posq, dev, cue)
        if len(vm) == 0:
            return out
    node = torch.div(vm, scale, rounding_mode="floor")
    child = torch.div(vm, half, rounding_mode="floor") - 2 * node
    cidx = child[:, 0] * 4 + child[:, 1] * 2 + child[:, 2]
    kc, cc = torch.unique(_pack(node) * 8 + cidx, return_counts=True)
    kn, cn = torch.unique(_pack(node), return_counts=True)
    kh, ch = torch.unique(_pack(torch.div(vm, half, rounding_mode="floor")), return_counts=True)   # child cells
    # all lookups of a level at once (2026-12-10: ~250 separate lookups per level cost 0.4 s per level on the GPU)
    c = coords.long()
    nk = _pack(c)
    ci = torch.arange(8, device=dev)
    out[:, :8] = torch.log1p(_lookup(kc, cc, (nk[:, None] * 8 + ci[None]).reshape(-1)).view(N, 8))
    child_off = torch.stack([ci // 4, (ci // 2) % 2, ci % 2], 1)                              # (8, 3)
    nb27 = torch.tensor([(0, 0, 0)] + _NB26, device=dev)                                      # (27, 3)
    cells = (c * 2)[:, None, None, :] + child_off[None, :, None, :] + nb27[None, None, :, :]  # (N, 8, 27, 3)
    acc = _lookup(kh, ch, _pack(cells.reshape(-1, 3))).view(N, 8, 27).sum(2)
    out[:, 8:16] = torch.log1p(acc)
    nb26 = torch.tensor(_NB26, device=dev)
    tot = _lookup(kn, cn, _pack((c[:, None, :] + nb26[None]).reshape(-1, 3))).view(N, 26).sum(1)
    out[:, 16] = torch.log1p(tot)
    return out


class PrevPrior(nn.Module):
    def __init__(self, channels: int, hidden: int = 64):
        super().__init__()
        d_in = N_FEAT
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0x9EE7 + d_in)
            self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, channels))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, level) -> torch.Tensor:
        sensor = level.cache.get("sensor")
        if sensor is None or level.posq is None or sensor.get("prev") is None:
            return x
        f = level.cache.get("prev_feats")
        if f is None:
            with torch.no_grad():
                f = prev_features(level.coords, level.scale, float(level.posq), sensor)
            level.cache["prev_feats"] = f
        return x + self.mlp(f.to(x.dtype)).to(x.dtype)
