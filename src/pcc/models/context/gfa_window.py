"""GFA-W (window GFA): GLIC's fixed-shape graph aggregation on serialised LiDAR voxels (ADR-0009, HB-69).

GLIC (third_party/GLIC/glic_model/layers/graph_*.py) keeps "where to look" and "how many" almost free by fixing
the shape of the computation: the 64 nodes of an 8x8 window share one candidate set (the 16x16 region around it,
or a global lattice), similarity and attention are dense (64 x 256) products per window, "where" is a threshold
mask and "how many" is a per-window edge budget. The cost is set by the number of candidates only.

Here the voxels of a level are serialised - Morton order (ELiC's own order: free) or the range-image column-major
"scan" order (azimuth column, then elevation) - and the sequence is cut into windows of P nodes. Every window
shares the candidates [start - span, end + span) of the sequence: an unfold of the index sequence, no per-node
candidate lists. Layers alternate the order (Morton: spatial neighbours; scan: adjacent rings at the same
azimuth), as GLIC alternates its local and global layers: mixing both candidate sets in one layer would break the
sharing.

  where     : each query keeps its top-k_i keys by the head-averaged attention logits (learned similarity +
              geometry bias). The logits are computed for the attention anyway. k_mean=None keeps all keys.
  how many  : k_i from a per-window budget (valid queries x k_mean), split by a complexity score: uniform,
              feature1d (RMS of the feature difference along the order: GLIC's Sobel RMS in 1-D) or entropy
              (of the stage-1 prediction; s1 only).
  geometry  : logit bias from two tables over log-bucketed relative positions (Cartesian; spherical dr, r*daz,
              r*del), each table a small MLP evaluated on the bucket centres once per call (GLIC / Swin-v2 CPB):
              no per-pair MLP. Position message: attention-weighted mean of the keys' window-relative coordinates
              minus the query's own, per head, slog-scaled, linear to C (exact for features linear in position).
  geometry="rope": no per-pair work at all. q and k are rotated by the azimuth and elevation (multi-frequency
              RoPE, as GFA-3D's HB-47), so the logits depend on the relative angles; the position features ride in
              the values; the attention is one fused kernel (scaled_dot_product_attention, fp32). Stage 0 of ADR-0009
              showed that materialising per-pair tensors (bucket indices, bias) is what makes the "cpb" path slow.

Windows, bucket indices and position features depend only on decoded integer coordinates and the sensor origin
(stable sorts): the decoder rebuilds them. They are cached per level and shared by the modules of the level that
use the same order and window settings. Residual branches are zero-initialised: an untrained module is the
identity, so training starts from the ELiC function.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from pcc.graph.neighbors import column_major_order, morton_order, spherical

ORDERS = ("morton", "scan", "morton_shift")
DEGREES = ("uniform", "feature1d", "entropy")
GEOMETRIES = ("cpb", "rope")
POS_DIM = 6   # x, y, z, r (voxels), az, el (rad)


def _slog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log2(1.0 + x.abs())


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def _bucket3(d0, d1, d2, per_octave: int, nmax: int) -> torch.Tensor:
    """Flat index of the signed log buckets of three offsets (int16; table size (2 nmax + 1)^3 <= 32767)."""
    S = 2 * nmax + 1

    def b(v):
        return (torch.sign(v) * torch.round(per_octave * torch.log2(1.0 + v.abs())).clamp_max(nmax)).long() + nmax

    return ((b(d0) * S + b(d1)) * S + b(d2)).to(torch.int16)


@torch.no_grad()
def build_layout(coords: torch.Tensor, origin: torch.Tensor | None, order: str, P: int, span: int,
                 col_deg: float, per_octave: int, nmax: int, pair_chunk: int = 1 << 22, pairs: bool = True) -> dict:
    """Windows of one level in one order (decoder-reproducible).

    q_idx (Wn, P) / k_idx (Wn, L = P + 2 span): node index at each query / key slot (-1 = padding);
    fq / fk: window-relative position features (x, y, z, r, az, el; centre = first query of the window);
    rq: absolute range of each query; ic / isph (Wn, P, L): bucket indices of the Cartesian / spherical offsets
    (only if pairs); allowed (Wn, P, L): valid key and not the query itself; az / el: per-node angles (or None)."""
    N, dev = coords.shape[0], coords.device
    sph = spherical(coords, origin) if origin is not None else None
    if order == "scan" and sph is not None:
        perm = column_major_order(sph[1], sph[2], col_deg)
    elif order == "morton_shift":
        perm = morton_order(coords, shift=1)
    else:   # "morton": ELiC levels are Morton-sorted already (also the fallback of "scan" without a sensor origin)
        perm = None
    Wn = max(1, (N + P - 1) // P)
    Np, L = Wn * P, P + 2 * span
    seq = torch.arange(N, device=dev) if perm is None else perm
    idx = torch.full((Np + 2 * span,), -1, dtype=torch.long, device=dev)
    idx[span:span + N] = seq
    q_idx = idx[span:span + Np].view(Wn, P)
    k_idx = idx.unfold(0, L, P).contiguous()
    assert k_idx.shape == (Wn, L), (k_idx.shape, Wn, L)
    f = coords.float()
    if sph is not None:
        f = torch.cat([f, sph[0][:, None], sph[1][:, None], sph[2][:, None]], dim=1)
    else:
        f = torch.cat([f, f.new_zeros(N, 3)], dim=1)
    centre = f[q_idx[:, 0]]                                     # the first query of a window is always valid

    def rel(ix):
        r = f[ix.clamp_min(0)] - centre[:, None, :]
        r = torch.cat([r[..., :4], _wrap(r[..., 4:5]), r[..., 5:6]], dim=-1)
        return r * (ix >= 0)[..., None]

    fq, fk = rel(q_idx), rel(k_idx)
    rq = f[q_idx.clamp_min(0), 3] if sph is not None else torch.zeros((Wn, P), device=dev)
    ic = isph = None
    if pairs:
        ic = torch.empty((Wn, P, L), dtype=torch.int16, device=dev)
        isph = torch.empty((Wn, P, L), dtype=torch.int16, device=dev)
    step = max(1, pair_chunk // (P * L))
    for w0 in (range(0, Wn, step) if pairs else ()):
        w1 = min(Wn, w0 + step)
        d = fk[w0:w1, None, :, :] - fq[w0:w1, :, None, :]       # (w, P, L, 6)
        ic[w0:w1] = _bucket3(d[..., 0], d[..., 1], d[..., 2], per_octave, nmax)
        r = rq[w0:w1, :, None]
        isph[w0:w1] = _bucket3(d[..., 3], _wrap(d[..., 4]) * r, d[..., 5] * r, per_octave, nmax)
    inv = None
    if perm is not None:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(N, device=dev)
    kvalid = k_idx >= 0
    selfm = torch.zeros((P, L), dtype=torch.bool, device=dev)
    selfm[torch.arange(P, device=dev), torch.arange(P, device=dev) + span] = True
    return dict(N=N, Wn=Wn, P=P, L=L, span=span, perm=perm, inv=inv, q_idx=q_idx, k_idx=k_idx,
                qvalid=q_idx >= 0, kvalid=kvalid, nkeys=(kvalid.sum(1) - 1).clamp_min(0),
                allowed=kvalid[:, None, :] & ~selfm[None], fq=fq, fk=fk, rq=rq, ic=ic, isph=isph,
                has_sph=sph is not None, az=None if sph is None else sph[1], el=None if sph is None else sph[2])


class GFAWindow(nn.Module):
    def __init__(self, channels: int, heads: int = 4, order: str = "morton", window: int = 64,
                 span: int | None = None, k_mean: float | None = None, degree: str = "uniform",
                 diff_scale: float = 1.5, k_min: int = 1, col_deg: float = 0.4, bucket_per_octave: int = 2,
                 bucket_max: int = 15, cpb_hidden: int = 64, rel_pos_value: bool = True, ffn_ratio: float = 2.0,
                 use_checkpoint: bool = True, pair_chunk: int = 1 << 23, geometry: str = "cpb",
                 rope_max: float = 1024.0, rope_base: float = 4.0):
        super().__init__()
        assert channels % heads == 0
        assert order in ORDERS, order
        assert degree in DEGREES, degree
        assert geometry in GEOMETRIES, geometry
        assert (2 * bucket_max + 1) ** 3 <= 32767, "bucket indices are stored as int16"
        hd = channels // heads
        assert geometry != "rope" or hd % 4 == 0, "rope needs a head dimension divisible by 4"
        self.geometry = geometry
        self.register_buffer("rope_freqs", torch.tensor([rope_max / rope_base ** f for f in range(hd // 4)]),
                             persistent=False)
        self.C, self.H = channels, heads
        self.order, self.P = order, int(window)
        self.span = self.P // 2 if span is None else int(span)
        self.k_mean = None if not k_mean else float(k_mean)
        self.degree, self.diff_scale, self.k_min = degree, float(diff_scale), int(k_min)
        self.col_deg, self.per_octave, self.nmax = float(col_deg), int(bucket_per_octave), int(bucket_max)
        self.use_checkpoint, self.pair_chunk = use_checkpoint, int(pair_chunk)
        L = self.P + 2 * self.span
        selfm = torch.zeros((self.P, L), dtype=torch.bool)
        selfm[torch.arange(self.P), torch.arange(self.P) + self.span] = True
        self.register_buffer("self_mask", selfm, persistent=False)
        S = 2 * self.nmax + 1
        g = torch.arange(-self.nmax, self.nmax + 1, dtype=torch.float32) / self.per_octave / 8.0
        centres = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), dim=-1).reshape(S ** 3, 3)
        self.register_buffer("centres", centres, persistent=False)

        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.q = nn.Linear(channels, channels)
        self.kv = nn.Linear(channels, 2 * channels)
        self.proj = nn.Linear(channels, channels)
        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones(heads)))
        self.cpb_cart = self.cpb_sph = None
        if geometry == "cpb":
            self.cpb_cart = nn.Sequential(nn.Linear(3, cpb_hidden), nn.ReLU(inplace=True),
                                          nn.Linear(cpb_hidden, heads, bias=False))
            self.cpb_sph = nn.Sequential(nn.Linear(3, cpb_hidden), nn.ReLU(inplace=True),
                                         nn.Linear(cpb_hidden, heads, bias=False))
        self.pos_v = nn.Linear(heads * POS_DIM, channels) if rel_pos_value else None
        hid = int(channels * ffn_ratio)
        self.ffn = nn.Sequential(nn.Linear(channels, hid), nn.GELU(), nn.Linear(hid, channels))
        for m in (self.proj, self.ffn[-1]):  # identity at initialisation
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.last_stats: dict = {}

    # ------------------------------------------------------------------ layout and quotas (no grad)
    def layout(self, level) -> dict:
        origin = level.origin()
        order = "morton" if (self.order == "scan" and origin is None) else self.order
        pairs = self.geometry == "cpb"
        key = ("win", order, self.P, self.span, self.col_deg if order == "scan" else None,
               (self.per_octave, self.nmax) if pairs else None)
        if key not in level.cache:
            level.cache[key] = build_layout(level.coords, origin, order, self.P, self.span, self.col_deg,
                                            self.per_octave, self.nmax, pairs=pairs)
        return level.cache[key]

    @torch.no_grad()
    def quota(self, x: torch.Tensor, level, lay: dict) -> torch.Tensor | None:
        """(Wn, P) number of keys each query keeps, or None (keep all)."""
        if self.k_mean is None:
            return None
        Wn, P, N = lay["Wn"], lay["P"], lay["N"]
        nkeys = lay["nkeys"][:, None]
        c = None
        if self.degree == "feature1d":
            xs = x.detach().float() if lay["perm"] is None else x.detach().float()[lay["perm"]]
            d = torch.empty_like(xs)
            if N > 2:
                d[1:-1] = 0.5 * (xs[2:] - xs[:-2])
            if N > 1:
                d[0], d[-1] = xs[1] - xs[0], xs[-1] - xs[-2]
            else:
                d.zero_()
            c = d.pow(2).mean(1).sqrt()
        elif self.degree == "entropy" and level.cache.get("q1_logits") is not None:
            logp = torch.log_softmax(level.cache["q1_logits"].float(), dim=-1)
            c = -(logp.exp() * logp).sum(-1) / math.log(2.0) + 0.05
            c = c if lay["perm"] is None else c[lay["perm"]]
        if c is None:   # uniform (or entropy before stage 1)
            k = torch.full((Wn, P), round(self.k_mean), dtype=torch.long, device=x.device)
        else:
            mu = c.mean()
            c = (mu + (c - mu) / self.diff_scale).clamp_min(1e-6)
            cw = torch.zeros(Wn * P, device=x.device)
            cw[:N] = c
            cw = cw.view(Wn, P)
            nq = lay["qvalid"].sum(1, keepdim=True)
            k = torch.round(self.k_mean * nq * cw / cw.sum(1, keepdim=True).clamp_min(1e-12)).long()
            k = k.clamp_min(self.k_min)
        return torch.minimum(k, nkeys)

    # ------------------------------------------------------------------ aggregation
    def _block(self, x: torch.Tensor, lay: dict, kq: torch.Tensor | None) -> torch.Tensor:
        N, C, H = x.shape[0], self.C, self.H
        d = C // H
        Wn, P, L = lay["Wn"], lay["P"], lay["L"]
        h = self.norm1(x)
        scale = torch.exp(torch.clamp(self.logit_scale, max=math.log(100.0))).float()
        q = F.normalize(self.q(h).view(N, H, d).float(), dim=-1) * scale[None, :, None]   # cosine * scale
        kv = self.kv(h).view(N, 2, H, d)
        k = F.normalize(kv[:, 0].float(), dim=-1)
        v = kv[:, 1].float()
        tab = (self.cpb_cart(self.centres).float(), self.cpb_sph(self.centres).float())   # (S^3, H) each
        use_pos = self.pos_v is not None
        outs, pos_outs = [], []
        step = max(1, self.pair_chunk // (H * P * L))
        for w0 in range(0, Wn, step):
            w1 = min(Wn, w0 + step)
            qi, ki = lay["q_idx"][w0:w1].clamp_min(0), lay["k_idx"][w0:w1].clamp_min(0)
            Q = q[qi].permute(0, 2, 1, 3)                       # (w, H, P, d)
            K = k[ki].permute(0, 2, 1, 3)                       # (w, H, L, d)
            V = v[ki].permute(0, 2, 1, 3)
            bias = 16 * torch.sigmoid(tab[0][lay["ic"][w0:w1].long()] + tab[1][lay["isph"][w0:w1].long()])
            logits = Q @ K.transpose(-1, -2) + bias.permute(0, 3, 1, 2)          # (w, H, P, L)
            allowed = lay["allowed"][w0:w1]                                       # (w, P, L)
            if kq is not None:   # where: top-k_i keys by the head-averaged logits (threshold = k_i-th value)
                s = logits.detach().mean(1).masked_fill(~allowed, float("-inf"))
                srt = torch.sort(s, dim=-1, descending=True).values
                thr = srt.gather(-1, (kq[w0:w1] - 1).clamp_min(0)[..., None])
                allowed = allowed & (s >= thr) & (kq[w0:w1] > 0)[..., None]
            att = torch.softmax(logits.masked_fill(~allowed[:, None], -1e9), dim=-1) * allowed[:, None]
            outs.append((att @ V).permute(0, 2, 1, 3).reshape(-1, H, d))       # (w*P, H, d) in sequence order
            if use_pos:
                m = att @ lay["fk"][w0:w1, None]                                  # (w, H, P, 6)
                has = allowed.any(-1)[:, None, :, None]
                rel = (m - lay["fq"][w0:w1, None]) * has
                r = lay["rq"][w0:w1, None, :, None]
                rel = torch.cat([rel[..., :4], _wrap(rel[..., 4:5]) * r, rel[..., 5:6] * r], dim=-1)
                pos_outs.append(_slog(rel).permute(0, 2, 1, 3).reshape(-1, H * POS_DIM))
        o = torch.cat(outs, 0)[:N].reshape(N, C)
        if use_pos:
            o = o + self.pos_v(torch.cat(pos_outs, 0)[:N].to(x.dtype)).float()
        if lay["inv"] is not None:
            o = o[lay["inv"]]                                    # sequence order -> node order
        x = x + self.proj(o.to(x.dtype))
        return x + self.ffn(self.norm2(x))

    def _rotate(self, t: torch.Tensor, az: torch.Tensor, el: torch.Tensor) -> torch.Tensor:
        """RoPE on (N, H, d): pairs of [0, d/2) rotated by azimuth * freqs, pairs of [d/2, d) by elevation * freqs."""
        fr = self.rope_freqs.double()   # float64: angles reach ~3e3 rad, where float32 resolves only ~2e-4 rad
        ang = torch.cat([az.double()[:, None] * fr, el.double()[:, None] * fr], dim=1)   # (N, d/2)
        c, s_ = torch.cos(ang).to(t.dtype)[:, None, :], torch.sin(ang).to(t.dtype)[:, None, :]
        t1, t2 = t[..., 0::2], t[..., 1::2]
        return torch.stack([t1 * c - t2 * s_, t1 * s_ + t2 * c], dim=-1).flatten(-2)

    def _block_rope(self, x: torch.Tensor, lay: dict, kq: torch.Tensor | None, sdpa: bool = True) -> torch.Tensor:
        N, C, H = x.shape[0], self.C, self.H
        d = C // H
        Wn, P, L = lay["Wn"], lay["P"], lay["L"]
        h = self.norm1(x)
        scale = torch.exp(torch.clamp(self.logit_scale, max=math.log(100.0))).float()
        q = F.normalize(self.q(h).view(N, H, d).float(), dim=-1)
        kv = self.kv(h).view(N, 2, H, d)
        k = F.normalize(kv[:, 0].float(), dim=-1)
        v = kv[:, 1].float()
        if lay["az"] is not None:
            q, k = self._rotate(q, lay["az"], lay["el"]), self._rotate(k, lay["az"], lay["el"])
        q = q * scale[None, :, None]
        use_pos = self.pos_v is not None
        D = d if not use_pos else 8 * math.ceil((d + POS_DIM) / 8)   # one head dim for q, k, v (zero padding)
        outs, pos_outs = [], []
        step = max(1, self.pair_chunk // (H * P * L))
        with torch.autocast("cuda", enabled=False):
            for w0 in range(0, Wn, step):
                w1 = min(Wn, w0 + step)
                qi, ki = lay["q_idx"][w0:w1].clamp_min(0), lay["k_idx"][w0:w1].clamp_min(0)
                w = w1 - w0
                Qn, Kn = q[qi], k[ki]                                   # (w, P, H, d), (w, L, H, d)
                allowed = lay["allowed"][w0:w1]
                if kq is not None:   # where: top-k_i keys by the head-averaged logits (one matmul over C)
                    s = (Qn.reshape(w, P, C) @ Kn.reshape(w, L, C).transpose(1, 2)).detach() / H
                    s = s.masked_fill(~allowed, float("-inf"))
                    thr = torch.sort(s, dim=-1, descending=True).values.gather(-1, (kq[w0:w1] - 1).clamp_min(0)[..., None])
                    allowed = allowed & (s >= thr) & (kq[w0:w1] > 0)[..., None]
                Q, K, V = Qn.permute(0, 2, 1, 3), Kn.permute(0, 2, 1, 3), v[ki].permute(0, 2, 1, 3)
                if D > d:
                    pad = (0, D - d)
                    Q, K = F.pad(Q, pad), F.pad(K, pad)
                    fk = lay["fk"][w0:w1, None].expand(w, H, L, POS_DIM)
                    V = torch.cat([V, fk, V.new_zeros(w, H, L, D - d - POS_DIM)], dim=-1)
                if sdpa:
                    o = F.scaled_dot_product_attention(Q.contiguous(), K.contiguous(), V.contiguous(),
                                                       attn_mask=allowed[:, None], scale=1.0)
                else:   # reference path (tests): explicit softmax
                    logits = (Q @ K.transpose(-1, -2)).masked_fill(~allowed[:, None], float("-inf"))
                    o = torch.softmax(logits, dim=-1) @ V
                has = allowed.any(-1)[:, None, :, None]
                o = torch.nan_to_num(o) * has                          # queries without keys: no message
                outs.append(o[..., :d].permute(0, 2, 1, 3).reshape(-1, C))
                if use_pos:
                    rel = (o[..., d:d + POS_DIM] - lay["fq"][w0:w1, None]) * has
                    r = lay["rq"][w0:w1, None, :, None]
                    rel = torch.cat([rel[..., :4], _wrap(rel[..., 4:5]) * r, rel[..., 5:6] * r], dim=-1)
                    pos_outs.append(_slog(rel).permute(0, 2, 1, 3).reshape(-1, H * POS_DIM))
        o = torch.cat(outs, 0)[:N]
        if use_pos:
            o = o + self.pos_v(torch.cat(pos_outs, 0)[:N].to(x.dtype)).float()
        if lay["inv"] is not None:
            o = o[lay["inv"]]
        x = x + self.proj(o.to(x.dtype))
        return x + self.ffn(self.norm2(x))

    def forward(self, x: torch.Tensor, level) -> torch.Tensor:
        if x.shape[0] < 2:
            return x
        lay = self.layout(level)
        kq = self.quota(x, level, lay)
        self.last_stats = dict(bitdepth=level.bitdepth, order=self.order, nodes=lay["N"], windows=lay["Wn"],
                               quota=kq)
        block = self._block_rope if self.geometry == "rope" else self._block
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(block, x, lay, kq, use_reentrant=False)
        return block(x, lay, kq)
