"""Learned range coding on the acquisition graph (HB-87; EXP-0136 onward).

Every point (laser k, firing j) is coded as one integer: the index of its range bin along its ray,
e = round(r / dr) with dr = posQ / |d|_1 (the mean spacing at which the ray crosses voxel faces; ANA-0009). The ray
direction is taken as known ("exact rays"): ANA-0010 shows the decoder can rebuild it to ~0.02-0.04 mrad from a
sensor model plus per-firing step classes; those bits and the lateral corrections are counted separately.

Decoding order "raster": laser by laser (top first), each laser in firing order. The context of a point is a fixed
set of slots on the acquisition graph, all decoded before it:
  - the P previous firings of the same laser,
  - for each row above (k - 1, k - 2, ...), the firings of that laser nearest in azimuth on both sides
    (the whole row above is decoded).
Neighbours contribute only *decoded* information: the centre of their voxel (range, azimuth, elevation).

The model maps the slot features to a mixture of logistics over log r; the bits of a point are
-log2 P(bin e) with the bin taken in log r. `rows_above=()` keeps only the same-laser chain (control without the
cross-laser edges of the graph).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

OFF_MM = 131072.0
TWO_PI = 2.0 * math.pi


def wrap_pi(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, TWO_PI) - math.pi


def voxel_centres(xyz: torch.Tensor, posq: float) -> torch.Tensor:
    """Centres (m) of the voxels of the benchmark quantisation round((p * 1000 + 2^17) / posQ)."""
    q = torch.round((xyz * 1000.0 + OFF_MM) / posq)
    return (q * posq - OFF_MM) / 1000.0


def build_context(xyz: torch.Tensor, laser: torch.Tensor, fid: torch.Tensor, posq: float, prev: int = 4,
                  rows_above: tuple = ((1, (-3, -2, -1, 0, 1, 2)), (2, (-2, -1, 0, 1)))) -> dict:
    """Slots, features and targets of a batch of scans (concatenated; sorted by fid, laser, azimuth).

    xyz float64 (N, 3) exact points (m); laser, fid int64 (N,).
    """
    N = xyz.shape[0]
    dev = xyz.device
    th = torch.remainder(torch.atan2(xyz[:, 1], xyz[:, 0]), TWO_PI)
    r = xyz.norm(dim=1)
    el = torch.asin((xyz[:, 2] / r).clamp(-1, 1))
    c = voxel_centres(xyz, posq)
    rd = c.norm(dim=1).clamp_min(1e-3)
    thd = torch.remainder(torch.atan2(c[:, 1], c[:, 0]), TWO_PI)
    eld = torch.asin((c[:, 2] / rd).clamp(-1, 1))
    dr = (posq / 1000.0) * r / xyz.abs().sum(dim=1)            # posQ / |d|_1
    e = torch.round(r / dr)
    key = fid.double() * 1000.0 + laser.double() * 8.0 + th
    ar = torch.arange(N, device=dev)

    idx, val, kind = [], [], []
    for m in range(1, prev + 1):
        j = ar - m
        jc = j.clamp_min(0)
        idx.append(jc)
        val.append((j >= 0) & (fid[jc] == fid) & (laser[jc] == laser))
        kind.append(0)
    for o, offs in rows_above:
        j0 = torch.searchsorted(key, key - 8.0 * o)
        for a in offs:
            j = j0 + a
            jc = j.clamp(0, N - 1)
            idx.append(jc)
            val.append((j >= 0) & (j < N) & (fid[jc] == fid) & (laser[jc] == laser - o))
            kind.append(o)
    nb = torch.stack(idx, 1)
    ok = torch.stack(val, 1)
    kind = torch.tensor(kind, device=dev)

    dphi = wrap_pi(thd[nb] - th[:, None])
    dphi = torch.where(ok, dphi, torch.zeros_like(dphi))

    # base prediction: LOCO-I median of L (previous firing), U (nearest of the row above), UL (row above at L)
    rL = rd[nb[:, 0]]
    L_ok = ok[:, 0]
    row1 = (kind == 1).nonzero().flatten()
    if len(row1):
        d1 = dphi[:, row1].abs().masked_fill(~ok[:, row1], float("inf"))
        best = d1.argmin(1)
        U_idx = nb[:, row1].gather(1, best[:, None])[:, 0]
        U_ok = ok[:, row1].any(1)
        rU = rd[U_idx]
        jl = torch.searchsorted(key, key[nb[:, 0]] - 8.0)
        cand = torch.stack([(jl - 1).clamp(0, N - 1), jl.clamp(0, N - 1)], 1)
        cok = (fid[cand] == fid[:, None]) & (laser[cand] == (laser - 1)[:, None])
        cd = wrap_pi(th[cand] - th[nb[:, 0]][:, None]).abs().masked_fill(~cok, float("inf"))
        UL_idx = cand.gather(1, cd.argmin(1)[:, None])[:, 0]
        UL_ok = cok.any(1) & L_ok
        rUL = rd[UL_idx]
        med = torch.stack([rL, rU, (rL + rU - rUL).clamp(0.5, 150.0)], 1).median(1).values
        rhat = torch.where(L_ok & U_ok & UL_ok, med, torch.where(L_ok, rL, torch.where(U_ok, rU, torch.full_like(rL, 10.0))))
    else:
        rhat = torch.where(L_ok, rL, torch.full_like(rL, 10.0))
    lrhat = torch.log(rhat)

    lr_nb = torch.log(rd[nb])
    f_slot = torch.stack([
        ok.double(),
        dphi / 3e-3,
        ((eld[nb] - el[:, None]) / 3e-3).clamp(-20, 20),
        (lr_nb - lrhat[:, None]).clamp(-3, 3),
        lr_nb / 4.0,
    ], 2) * ok[..., None].double()
    f_glob = torch.stack([lrhat / 4.0, torch.full_like(lrhat, math.log2(posq) / 6.0), torch.sin(th), torch.cos(th), el * 10.0], 1)
    lo = torch.log(((e - 0.5) * dr).clamp_min(1e-4))
    hi = torch.log((e + 0.5) * dr)
    return dict(f_slot=f_slot.float(), f_glob=f_glob.float(), laser=laser, lrhat=lrhat, lo=lo, hi=hi, n=N)


def log_bin_prob(lo: torch.Tensor, hi: torch.Tensor, mu: torch.Tensor, log_s: torch.Tensor) -> torch.Tensor:
    """log(sigmoid((hi - mu) / s) - sigmoid((lo - mu) / s)), stable (float64)."""
    s = torch.exp(log_s)
    a = (lo[:, None] - mu) / s
    b = (hi[:, None] - mu) / s
    return b - F.softplus(a) - F.softplus(b) + torch.log(-torch.expm1((a - b).clamp(max=-1e-12)))


class LatticeRangeModel(nn.Module):
    """anchors=True (EXP-0143): besides the K free components (around the base prediction), one component per
    neighbour slot, centred at that neighbour's position projected on the target ray (plus a small learned offset):
    the model chooses which edge of the acquisition graph the point's surface continues along (a soft cut of the
    graph at depth edges). Invalid slots get no weight."""

    def __init__(self, n_slots: int, n_lasers: int = 64, width: int = 256, depth: int = 3, K: int = 5,
                 laser_emb: int = 16, anchors: bool = False, n_glob: int = 5, n_hyp: int = 0, slot_feats: int = 5,
                 lateral: bool = False):
        """n_hyp (EXP-0156): physical hypotheses from build_context(hyp=True), one anchored component each.
        slot_feats: 5 (build_context), 6 with the feedback feature of EXP-0157 (appended by the caller).
        lateral (EXP-0160): also code the voxel's lateral correction (per axis 15 classes, -7..7, axes in turn) from the
        hidden state and lat_f; the bits are added (escapes beyond +-7: +16 bits); last_parts keeps (range, lateral)."""
        super().__init__()
        self.K = K
        self.n_slots = n_slots
        self.n_hyp = n_hyp
        self.anchors = anchors
        self.lateral = lateral
        self.last_parts = None
        self.emb = nn.Embedding(n_lasers + 1, laser_emb)
        d_in = n_slots * slot_feats + n_glob + laser_emb
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.GELU()]
            d = width
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(width, 3 * K)
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.zero_()
            self.head.bias[K:2 * K] = torch.linspace(-0.5, 0.5, K) * 0.1   # spread the means a little
            self.head.bias[2 * K:] = torch.linspace(-7.0, -2.0, K)          # scales from 0.1% to 13% of r
        if lateral:
            # per axis 15 classes (-7..7); y sees x's correction and z sees x's and y's (one-hot, decoded first)
            self.lat_trunk = nn.Sequential(nn.Linear(width + 12, 128), nn.GELU())
            self.lat_heads = nn.ModuleList([nn.Linear(128 + 15 * a_, 15) for a_ in range(3)])
        if anchors:
            A = n_slots + n_hyp
            self.anchor_head = nn.Linear(width, 3 * A)                      # weight logit, offset, log scale per anchor
            nn.init.zeros_(self.anchor_head.weight)
            with torch.no_grad():
                self.anchor_head.bias.zero_()
                self.anchor_head.bias[:A] = -2.0
                self.anchor_head.bias[2 * A:] = -5.0

    def forward(self, ctx: dict) -> torch.Tensor:
        """Bits per point (float64, (N,))."""
        x = torch.cat([ctx["f_slot"].flatten(1), ctx["f_glob"], self.emb(ctx["laser"].clamp(0, self.emb.num_embeddings - 1))], 1)
        z = self.mlp(x)
        h = self.head(z).double()
        K = self.K
        logit, dmu, log_s = h[:, :K], h[:, K:2 * K], h[:, 2 * K:]
        mu = ctx["lrhat"][:, None] + dmu
        if self.anchors:
            S = self.n_slots + self.n_hyp
            ha = self.anchor_head(z).double()
            okA = ctx["ok"] if self.n_hyp == 0 else torch.cat([ctx["ok"], ctx["ok_hyp"]], 1)
            lsA = ctx["ls_nb"] if self.n_hyp == 0 else torch.cat([ctx["ls_nb"], ctx["ls_hyp"]], 1)
            a_logit = ha[:, :S].masked_fill(~okA, float("-inf"))
            a_mu = lsA + 0.01 * torch.tanh(ha[:, S:2 * S])                   # within 1% of the anchor's range
            logit = torch.cat([logit, a_logit], 1)
            mu = torch.cat([mu, a_mu], 1)
            log_s = torch.cat([log_s, ha[:, 2 * S:]], 1)
        log_s = log_s.clamp(-14.0, 3.0)
        lp = log_bin_prob(ctx["lo"], ctx["hi"], mu, log_s)
        lp = torch.logsumexp(F.log_softmax(logit, 1) + lp, 1)
        bits = -lp.clamp_min(-30.0 * math.log(2)) / math.log(2)
        if self.lateral and ctx.get("no_lateral", False):          # HB-158: the depth objective only
            self.last_parts = (bits.detach(), torch.zeros_like(bits))
            return bits
        if self.lateral:
            hz = self.lat_trunk(torch.cat([z, ctx["lat_f"]], 1))
            cls = ctx["lat_cls"]
            onehot = F.one_hot(cls, 15).to(hz.dtype)
            lb = torch.zeros_like(bits)
            for a_ in range(3):
                inp = torch.cat([hz] + [onehot[:, b_] for b_ in range(a_)], 1)
                ll = F.log_softmax(self.lat_heads[a_](inp).double(), 1)
                lb = lb - ll.gather(1, cls[:, a_:a_ + 1])[:, 0] / math.log(2)
            lb = torch.where(ctx["lat_esc"], lb + 16.0, lb)                   # escape: raw value
            self.last_parts = (bits.detach(), lb.detach())
            return bits + lb
        return bits
