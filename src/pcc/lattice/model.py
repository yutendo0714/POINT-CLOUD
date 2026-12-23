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
import torch.utils.checkpoint as tcheckpoint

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


# HB-181 (2026-12-19): the message groups - a decoded return's posterior over its range components summed per edge type:
# free, same laser (and next), rows above 1 / 2 / 3, previous scan, physical hypotheses
MSG_G = 7
_MSG_KIND = {0: 1, 100: 1, 1: 2, 2: 3, 3: 4, 200: 5}


def msg_groups(model, kinds) -> torch.Tensor:
    """(C, MSG_G) 0/1: the components (K free, the slots by their edge kind, the hypotheses) to the message groups."""
    C = model.K + len(kinds) + model.n_hyp
    G = torch.zeros(C, MSG_G, dtype=torch.float64)
    G[:model.K, 0] = 1.0
    for j, k in enumerate(kinds):
        G[model.K + j, _MSG_KIND.get(int(k), 0)] = 1.0
    G[model.K + len(kinds):, 6] = 1.0
    return G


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
                 lateral: bool = False, anchor_ptr: bool = False, slot_groups: tuple = (), anchor_free: bool = False,
                 anchor_mode: str = ""):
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
        self.anchor_ptr = bool(anchor_ptr) and anchors
        # ANA-0024 (2026-12-18): the neighbour components keep their masks, weights and scales, but their centres are
        # free (the base prediction + a learned offset, as the free components) instead of the neighbours' depths -
        # the control of 'where the peaks are put' at an equal number of components and output layer
        self.anchor_free = bool(anchor_free) and anchors
        # the review of 2026-12-21 (section 3.1): anchor_free changes two things at once - the centre's base (the
        # neighbour's depth -> the base prediction) and the offset's constraint (0.01 tanh -> free). anchor_mode separates
        # them: "pred_bounded" (base prediction + the same bounded offset) and "neighbor_free" (the neighbour's depth + a
        # free offset); "" keeps the default (neighbour + bounded) or anchor_free (base prediction + free)
        assert anchor_mode in ("", "pred_bounded", "neighbor_free"), anchor_mode
        assert not (anchor_mode and anchor_free), "anchor_mode and anchor_free are exclusive"
        self.anchor_mode = anchor_mode if anchors else ""
        if self.anchor_ptr:
            # HB-160 (2026-12-15): a pointer over the graph neighbours. The anchor head is positional (one output per
            # slot index); this adds, per anchor, a term scored from the anchor's own features and its relations to the
            # laser's previous return and to its neighbours in the same slot group (a boundary in the row above):
            # q(z)_c . k(f_j) for c in (logit, offset, log scale) plus a linear term of f_j. Zero at initialisation.
            self.slot_groups = tuple(int(g_) for g_ in slot_groups)
            assert sum(self.slot_groups) == n_slots, "slot_groups must cover the slots"
            self.slot_feats = slot_feats
            same = []
            for g_ in self.slot_groups:
                same += [True] * (g_ - 1) + [False]
            self.register_buffer("ptr_same", torch.tensor(same[:-1], dtype=torch.bool), persistent=False)
            pf, r = slot_feats + 3, 16
            self.ptr_k = nn.Linear(pf, r)
            self.ptr_q = nn.Linear(width, 3 * r)
            self.ptr_lin = nn.Linear(pf, 3)
            for m_ in (self.ptr_q, self.ptr_lin):
                nn.init.zeros_(m_.weight)
                nn.init.zeros_(m_.bias)

    def anchor_mu(self, ha: torch.Tensor, lsA: torch.Tensor, lrhat: torch.Tensor) -> torch.Tensor:
        """Centres (log depth) of the S anchored components from the anchor head's outputs ha: the anchor's log depth
        + a bounded offset; with anchor_free the neighbour slots' centres are the base prediction + a free offset."""
        S = self.n_slots + self.n_hyp
        mu = lsA + 0.01 * torch.tanh(ha[:, S:2 * S])                       # within 1% of the anchor's range
        if self.anchor_free:
            mu = torch.cat([lrhat[:, None] + ha[:, S:S + self.n_slots], mu[:, self.n_slots:]], 1)
        elif getattr(self, "anchor_mode", "") == "pred_bounded":
            mu = torch.cat([lrhat[:, None] + 0.01 * torch.tanh(ha[:, S:S + self.n_slots]), mu[:, self.n_slots:]], 1)
        elif getattr(self, "anchor_mode", "") == "neighbor_free":
            mu = torch.cat([lsA[:, : self.n_slots] + ha[:, S:S + self.n_slots], mu[:, self.n_slots:]], 1)
        return mu

    def anchor_raw(self, z: torch.Tensor, ctx: dict, t: torch.Tensor | None = None) -> torch.Tensor:
        """The anchor head's outputs (N, 3S) float64 - logits, offsets, log scales of the S anchors (slots, then the
        physical hypotheses) - with the pointer term of HB-160 if the model has one. t: the rows of ctx (the codec's
        query rows), None for all."""
        ha = self.anchor_head(z).double()
        if not self.anchor_ptr:
            return ha
        g = (lambda k_: ctx[k_]) if t is None else (lambda k_: ctx[k_][t])
        fs, ok = g("f_slot").float(), g("ok")
        ls = g("ls_nb").float()
        N = ls.shape[0]
        zero = torch.zeros_like(ls)
        dl1 = torch.where(ok & ok[:, :1], (ls - ls[:, :1]).clamp(-3, 3), zero)       # vs the previous return
        D = (ls[:, 1:] - ls[:, :-1]).clamp(-3, 3)
        D = torch.where(ok[:, 1:] & ok[:, :-1] & self.ptr_same[None, :], D, torch.zeros_like(D))
        dprev, dnext = F.pad(D, (1, 0)), F.pad(D, (0, 1))                           # adjacent slots of the group
        Fs = torch.cat([fs, torch.stack([dl1, dprev, dnext], 2)], 2)
        if self.n_hyp:
            lh, okh = g("ls_hyp").float(), g("ok_hyp")
            okf = okh.float()
            lr = g("lrhat").float()[:, None]
            fh = torch.zeros(N, self.n_hyp, self.slot_feats + 3, dtype=Fs.dtype, device=Fs.device)
            fh[..., 0] = okf
            fh[..., 3] = (lh - lr).clamp(-3, 3) * okf
            fh[..., 4] = lh / 4.0 * okf
            fh[..., self.slot_feats] = torch.where(okh & ok[:, :1], (lh - ls[:, :1]).clamp(-3, 3), torch.zeros_like(lh))
            Fs = torch.cat([Fs, fh], 1)
        k = self.ptr_k(Fs)                                                          # (N, S, r)
        q = self.ptr_q(z).view(N, 3, -1)                                           # (N, 3, r)
        P = torch.einsum("ncr,nsr->ncs", q, k) + self.ptr_lin(Fs).permute(0, 2, 1)  # (N, 3, S)
        return ha + P.reshape(N, -1).double()

    def mixture(self, ctx: dict):
        """The range mixture: (z, logit with -inf for invalid anchors, mu, log_s clamped) - the components are the K free
        ones, then the anchors (slots, then the physical hypotheses)."""
        x = torch.cat([ctx["f_slot"].flatten(1), ctx["f_glob"], self.emb(ctx["laser"].clamp(0, self.emb.num_embeddings - 1))], 1)
        if self.training and getattr(self, "ckpt_trunk", False) and torch.is_grad_enabled():
            # EXP-0283 / 0284 (2026-12-23): the trunk's activations are recomputed in the backward pass instead of
            # stored (the same computation; ~7 GB less at width 1024 with 2 scans per step)
            z = tcheckpoint.checkpoint(self.mlp, x, use_reentrant=False)
        else:
            z = self.mlp(x)
        h = self.head(z).double()
        K = self.K
        logit, dmu, log_s = h[:, :K], h[:, K:2 * K], h[:, 2 * K:]
        mu = ctx["lrhat"][:, None] + dmu
        if self.anchors:
            S = self.n_slots + self.n_hyp
            ha = self.anchor_raw(z, ctx)
            okA = ctx["ok"] if self.n_hyp == 0 else torch.cat([ctx["ok"], ctx["ok_hyp"]], 1)
            lsA = ctx["ls_nb"] if self.n_hyp == 0 else torch.cat([ctx["ls_nb"], ctx["ls_hyp"]], 1)
            a_logit = ha[:, :S].masked_fill(~okA, float("-inf"))
            a_mu = self.anchor_mu(ha, lsA, ctx["lrhat"])
            logit = torch.cat([logit, a_logit], 1)
            mu = torch.cat([mu, a_mu], 1)
            log_s = torch.cat([log_s, ha[:, 2 * S:]], 1)
        return z, logit, mu, log_s.clamp(-14.0, 3.0)

    def responsibilities(self, ctx: dict, groups: torch.Tensor) -> torch.Tensor:
        """HB-181: each point's posterior over its range components given its true bin (lo, hi), summed per group
        (groups: (C, G) 0/1, components to groups) -> (N, G). Float64."""
        _, logit, mu, log_s = self.mixture(ctx)
        lp = log_bin_prob(ctx["lo"], ctx["hi"], mu, log_s)
        post = torch.softmax(F.log_softmax(logit, 1) + lp, 1)
        return post @ groups.to(post.dtype)

    def forward(self, ctx: dict) -> torch.Tensor:
        """Bits per point (float64, (N,))."""
        z, logit, mu, log_s = self.mixture(ctx)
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
