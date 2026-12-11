"""Real bitstream for the lattice range coder (EXP-0167): encoder and decoder, lossless at posQ.

Bitstream:
  header: magic b"LAT3" (b"LAT2": the earlier step contexts) | posq (uint16, mm) | K (uint8) | per laser n_k (uint16) |
          th0_k, a_k, c_k (int16 x K each:
          th0 in 2 pi / 65536, the cone slope a = tan(elevation) in 2e-5, the cone apex height c in 1e-5 m)
          | m (6 x float32) | payload length (uint32) | payload (one stream of the upstream 16-bit arithmetic coder,
          16-symbol CDFs). (LAT1, the first version, stored th0 / a / c as float32: 0.060 bpp of header.)
  payload, in order:
    1. step classes (which 0.09-deg units returned): per laser, n_j = u_j - u_{j-1} >= 1 for j >= 1, as the 16-ary symbol
       min(n, 16) - 1 (15 = escape, then n - 16 in hexadecimal digits); adaptive integer counts per context. LAT2:
       (units since the last odd step, previous odd-step interval) - the beat of the firing period against the 0.09-deg
       grid (HB-116). LAT3 (HB-137, ANA-0018): the beat is shared by all lasers up to an offset, so where one of the
       six lasers above (decoded first) has been predicting this laser's odd steps, the context is that prediction.
    2. geometry in wavefront steps: a point is coded when its own laser is decoded up to it and the three lasers above
       are decoded past the window its context reads; every step codes at most one point per laser, in laser order -
       the same steps, batches and arithmetic on both sides. Per point:
       - an escape flag (2026-12-09): points the predicted ray cannot reach (behind its apex, beyond S1, or a
         degenerate segment; 4 of 2.8 M test points, in a frame whose laser split merged two lasers) are sent as raw
         voxel coordinates instead of the two items below;
       - the voxel along the predicted ray: 16-ary refinement of an interval of the ray (parts snapped to voxel
         entries; the probability of a part = the model's mixture mass over it), then the last <= ~50 voxels
         enumerated exactly (group of 16, then the voxel);
       - the lateral correction (true voxel - ray voxel) per axis, x then y then z: 15 classes (-7..7) from the model,
         symbol 15 = escape (|correction| > 7, then the sign and the magnitude). Since 2026-12-10 the escape has an
         adaptive probability and the magnitude an adaptive distribution (LatState; earlier streams do not decode).
Encoder choices (2026-12-10, HB-144; the decoder is unchanged - any symbols it can decode are a valid stream): the
decoder needs only the voxel set, so with free=True the encoder (a) picks, for every return, the cheapest split of its
voxel into (voxel along the ray, lateral correction) among the ray's voxels near the true projection, and (b) for a
return whose voxel is also covered by another return (coarse rates: many returns per voxel), may instead send any voxel
of the frame's set that its ray passes (lateral 0), if that is cheaper under the model - while every voxel keeps at least
one return. The decoded voxel set is unchanged (real_codec.py checks it).
The context of each point is build_context on a small local array: its laser's previous HIST returns and, for each
of the three lasers above, the window around the predicted azimuth. Decoded points enter as their voxel centres; the
point being coded enters as zeros (its context does not read it; tests/test_lattice_causality.py). The side
information is used in its quantised form on both sides.
"""
from __future__ import annotations

import math
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

from pcc.coding.codec import ac_ext
from pcc.lattice.context import UNIT, build_context, undo_motion
from pcc.lattice.model import OFF_MM, wrap_pi

S0, S1 = 0.02, 200.0           # the coded interval along every ray (m)
FINE_N = 48                    # refine by 16 parts while the interval holds more voxels than this (estimate)
P_AX = 64                      # plane crossings enumerated per axis in the last stage
HIST = 40                      # previous returns of the laser in the local array (Kalman window 32, median 8)
WIN = 18                       # row window half-width (points) around the predicted azimuth's insertion index
MAGIC = b"LAT3"                # LAT2 streams (step classes by code_steps) still decode
Q_TH0, Q_A, Q_C = 2 * math.pi / 65536, 2e-5, 1e-5


def quant_side(th0: np.ndarray, a: np.ndarray, c: np.ndarray):
    """int16 codes of the per-laser side information."""
    return (np.clip(np.round(np.angle(np.exp(1j * th0)) / Q_TH0), -32768, 32767).astype(np.int16),
            np.clip(np.round(a / Q_A), -32768, 32767).astype(np.int16),
            np.clip(np.round(c / Q_C), -32768, 32767).astype(np.int16))


# ----------------------------------------------------------------------------------------------------------- CDFs
def _wrap16(c: torch.Tensor) -> torch.Tensor:
    """int64 cumulative counts (0..65536) -> int16 as the upstream coder reads them (uint16 bit patterns)."""
    return ((c + 32768) % 65536 - 32768).to(torch.int16)


def cdf_from_probs(p: torch.Tensor) -> torch.Tensor:
    """(N, L <= 16) float64 probabilities -> (N, 17) int16 CDF; every symbol (padding included) gets >= 1/65536."""
    N, L = p.shape
    q = torch.zeros(N, 16, dtype=torch.float64)
    q[:, :L] = torch.nan_to_num(p.double(), nan=0.0, posinf=0.0).clamp_min(0)
    tot = q.sum(1, keepdim=True)
    uni = torch.zeros(N, 16, dtype=torch.float64)
    uni[:, :L] = 1.0 / L
    q = torch.where(tot > 1e-300, q / tot.clamp_min(1e-300), uni)
    c = torch.cat([torch.zeros(N, 1, dtype=torch.float64), q.cumsum(1)], 1)
    c = torch.round(c * (65536 - 16)).to(torch.int64) + torch.arange(17)
    c[:, 16] = 65536
    return _wrap16(c)


def cdf_from_counts(cnt: np.ndarray) -> torch.Tensor:
    """(16,) int64 counts >= 1 -> (1, 17) int16 CDF, integer arithmetic only."""
    cum = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    c = (cum * (65536 - 16)) // int(cum[-1]) + np.arange(17)
    c[16] = 65536
    return _wrap16(torch.from_numpy(c)[None])


UNIFORM16 = cdf_from_counts(np.ones(16, dtype=np.int64))
ESC_CDF = cdf_from_counts(np.array([10 ** 9] + [1] * 15, dtype=np.int64))   # symbol 1 = escape (16 bits), 0: 3.5e-4 bit


# --------------------------------------------------------------------------------------------- coder wrappers
class Enc:
    def __init__(self):
        self.e = ac_ext().ArithmeticEncoder16()
        self.bits = {}                      # item -> estimated bits (-log2 of the coded probability)

    def code(self, cdf: torch.Tensor, sym: torch.Tensor, item: str):
        sym = sym.to(torch.int64)
        if len(sym) == 0:
            return sym
        c = cdf.to(torch.int64) % 65536
        c[:, 16] = 65536
        w = (c.gather(1, sym[:, None] + 1) - c.gather(1, sym[:, None]))[:, 0].double()
        self.bits[item] = self.bits.get(item, 0.0) + float((16.0 - torch.log2(w)).sum())
        self.e.encode_chunk(cdf.contiguous(), sym.to(torch.int16).contiguous())
        return sym

    def finish(self) -> bytes:
        return bytes(self.e.finish())


class Dec:
    def __init__(self, payload: bytes):
        self.d = ac_ext().ArithmeticDecoder16()
        self.d.reset(payload)

    def code(self, cdf: torch.Tensor, sym, item: str):
        if cdf.shape[0] == 0:
            return torch.zeros(0, dtype=torch.int64)
        return self.d.decode_chunk(cdf.contiguous()).to(torch.int64)


def code_uint(cd, v: torch.Tensor | None, n: int, item: str) -> torch.Tensor:
    """n non-negative integers < 16**4 as (number of hex digits - 1) then the digits, all uniform."""
    if n == 0:
        return torch.zeros(0, dtype=torch.int64)
    nd = None if v is None else torch.clamp(torch.ceil(torch.log2(v.double() + 1) / 4), min=1).long() - 1
    nd = cd.code(UNIFORM16.expand(n, -1), nd, item)
    out = torch.zeros(n, dtype=torch.int64)
    for k in range(int(nd.max()) + 1):
        sel = nd >= k
        dg = None if v is None else (v[sel] >> (4 * k)) & 15
        dg = cd.code(UNIFORM16.expand(int(sel.sum()), -1), dg, item)
        out[sel] += dg << (4 * k)
    return out


# ----------------------------------------------------------------------------------------------- step classes
def code_steps(cd, u_list: list[np.ndarray] | None, counts: list[int]) -> list[np.ndarray]:
    """Step classes of every laser (u: cumulative units, u[0] = 0). Context (2026-12-08, HB-116): the units since the
    last odd step and the previous interval between odd steps (the beat of the firing period against the 0.09-deg
    grid): 0.384 bpp on 4 dev frames, against 0.415 with (previous step, units since)."""
    cnt = np.ones((16, 16, 16), dtype=np.int64)
    out = []
    for k, n_k in enumerate(counts):
        u = np.zeros(n_k, dtype=np.int64)
        pc, since, period, pos, last_odd = 15, 0, 0, 0, None
        for j in range(1, n_k):
            n_true = None if u_list is None else int(u_list[k][j] - u_list[k][j - 1])
            s_true = None if n_true is None else torch.tensor([min(n_true, 16) - 1])
            c = cnt[min(since, 15), period]
            s = int(cd.code(cdf_from_counts(c), s_true, "steps")[0])
            if s == 15:
                v = None if n_true is None else torch.tensor([n_true - 16])
                n_j = 16 + int(code_uint(cd, v, 1, "steps")[0])
            else:
                n_j = s + 1
            c[s] += 24
            if c.sum() > 60000:
                np.maximum(c // 2, 1, out=c)
            u[j] = u[j - 1] + n_j
            pos += n_j
            if n_j % 2 == 1:
                if last_odd is not None:
                    period = min(pos - last_odd, 15)
                last_odd, since = pos, 0
            else:
                since += n_j
            pc = s
        out.append(u)
    return out


def mask_offsets(th0: np.ndarray, unit: float, guard: float = 0.05) -> np.ndarray:
    """nuScenes (HB-152): each laser's first scene return as an absolute firing index from the sweep start (azimuth pi),
    from the dequantised start azimuths and the azimuth per firing (side information; the 32 lasers fire at the same
    azimuths to 0.01-0.05 deg, a firing is 0.33 deg)."""
    st = np.remainder(np.asarray(th0, dtype=np.float64) - np.pi + guard, 2 * np.pi) - guard
    return np.round(st / unit).astype(np.int64)


def code_steps_mask(cd, u_list: list[np.ndarray] | None, counts: list[int], f0: np.ndarray) -> list[np.ndarray]:
    """nuScenes (LATN, HB-152, 2026-12-11): per laser the return mask over its firings from the first scene return
    until counts[k] returns; context = (the laser's two previous bits, the laser above's bit at the same firing and at
    the next one - the acquisition graph's vertical edges, aligned by f0 - and the laser group). Adaptive counts."""
    cnt: dict = {}
    out, masks = [], []
    for k, n_k in enumerate(counts):
        if n_k == 0:
            out.append(np.zeros(0, dtype=np.int64))
            masks.append(None)
            continue
        bt = None
        if u_list is not None:
            bt = np.zeros(int(u_list[k][-1]) + 1, dtype=np.int64)
            bt[u_list[k]] = 1
        bits = [1]
        ones = 1
        up = masks[k - 1] if k > 0 else None
        j = 0
        while ones < n_k:
            j += 1
            p1 = bits[j - 1]
            p2 = bits[j - 2] if j >= 2 else 1
            if up is None:
                uu = un = 2
            else:
                idx = int(f0[k]) + j - up[0]
                uu = int(up[1][idx]) if 0 <= idx < len(up[1]) else 2
                un = int(up[1][idx + 1]) if 0 <= idx + 1 < len(up[1]) else 2
            ctx = (p1, p2, uu, un, min(k // 8, 3))
            c = cnt.get(ctx)
            if c is None:
                c = np.ones(16, dtype=np.int64)
                c[0] = c[1] = 32
                cnt[ctx] = c
            st_ = None if bt is None else torch.tensor([int(bt[j])])
            sym = int(cd.code(cdf_from_counts(c), st_, "steps")[0])
            c[sym] += 24
            if c.sum() > 60000:
                np.maximum(c // 2, 1, out=c)
            bits.append(sym)
            ones += sym
        b_ = np.asarray(bits, dtype=np.int64)
        out.append(np.nonzero(b_)[0].astype(np.int64))
        masks.append((int(f0[k]), b_))
    return out


class _Aligner:
    """LAT3 (HB-137, ANA-0018): tracks the offset between a laser's odd-step events and those of a laser decoded
    earlier (same rotor and firing clock: the 11 / 13-unit beat is shared up to an offset). Integer arithmetic only."""

    def __init__(self, E: np.ndarray, W: int = 24):
        self.E, self.W = E, W
        self.dlt, self.pred, self.hits = None, None, []

    def _score(self, recent: np.ndarray, dlt: int) -> int:
        E = self.E
        sh = recent - dlt
        ix = np.clip(np.searchsorted(E, sh), 1, len(E) - 1)
        dist = np.minimum(np.abs(E[ix] - sh), np.abs(E[ix - 1] - sh))
        return int((dist == 0).sum())

    def update(self, A: list[int]):
        ev = A[-1]
        if self.pred is not None:
            self.hits.append(int(ev == self.pred))
        self.pred = None
        if len(A) < 3:
            return
        recent = np.asarray(A[-self.W:], dtype=np.int64)
        E = self.E
        lo, hi = np.searchsorted(E, ev - 80), np.searchsorted(E, ev + 81)
        best_d, best_s = None, -1
        for dlt in sorted({ev - int(e) for e in E[lo:hi]}, key=lambda d: (abs(d), d)):
            sc = self._score(recent, dlt)
            if sc > best_s:
                best_d, best_s = dlt, sc
        if self.dlt is not None and self._score(recent, self.dlt) >= best_s - 1:
            best_d = self.dlt
        self.dlt = best_d
        if best_d is not None:
            nx = int(np.searchsorted(E, ev - best_d, side="right"))
            self.pred = int(E[nx]) + best_d if nx < len(E) else None

    def conf(self) -> int:
        return sum(self.hits[-4:])


def code_steps_xl(cd, u_list: list[np.ndarray] | None, counts: list[int], a0: list[int], R: int = 6) -> list[np.ndarray]:
    """LAT3 step classes (HB-137, ANA-0018: -6.6% on 20 dev frames): as code_steps, but where a laser decoded earlier
    (one of the R above) has predicted this laser's last odd-step events (at least 2 of the last 4 hits), the context
    is (that reference's next event + offset - current position, clipped; hits) instead of LAT2's (units since the
    last odd step, period). a0: each laser's start azimuth in units (from the quantised header). Integer only."""
    cnt_l = np.ones((16, 16, 16), dtype=np.int64)
    cnt_x = np.ones((23, 5, 16), dtype=np.int64)
    evs: list[np.ndarray] = []
    out = []
    for k, n_k in enumerate(counts):
        u = np.zeros(n_k, dtype=np.int64)
        refs = [_Aligner(evs[k - r]) for r in range(1, R + 1) if k - r >= 0 and len(evs[k - r]) > 3]
        A: list[int] = []
        since, period, pos, last_odd = 0, 0, 0, None
        for j in range(1, n_k):
            here = a0[k] + int(u[j - 1])
            best, bkey = None, None
            for al in refs:
                if al.pred is not None:
                    key = (sum(al.hits[-8:]), al.conf())
                    if bkey is None or key > bkey:
                        best, bkey = al, key
            if best is not None and best.conf() >= 2:
                c = cnt_x[int(np.clip(best.pred - here, -2, 20)) + 2, best.conf()]
            else:
                c = cnt_l[min(since, 15), period]
            n_true = None if u_list is None else int(u_list[k][j] - u_list[k][j - 1])
            s_true = None if n_true is None else torch.tensor([min(n_true, 16) - 1])
            s = int(cd.code(cdf_from_counts(c), s_true, "steps")[0])
            if s == 15:
                v = None if n_true is None else torch.tensor([n_true - 16])
                n_j = 16 + int(code_uint(cd, v, 1, "steps")[0])
            else:
                n_j = s + 1
            c[s] += 24
            if c.sum() > 60000:
                np.maximum(c // 2, 1, out=c)
            u[j] = u[j - 1] + n_j
            pos += n_j
            if n_j % 2 == 1:
                if last_odd is not None:
                    period = min(pos - last_odd, 15)
                last_odd, since = pos, 0
                A.append(a0[k] + (int(u[j]) if n_j == 1 else int(u[j - 1]) + 1))
                for al in refs:
                    al.update(A)
            else:
                since += n_j
        evs.append(np.asarray(A, dtype=np.int64))
        out.append(u)
    return out


def start_units(th0_codes: np.ndarray) -> list[int]:
    """Each laser's start azimuth in 0.09-deg units, from the quantised header (the same on both sides)."""
    return [int(round(float(c) * Q_TH0 / UNIT)) for c in np.asarray(th0_codes, dtype=np.int64)]


# ------------------------------------------------------------------------------------------------ the ray
def vox_at(s: torch.Tensor, o: torch.Tensor, d: torch.Tensor, posq: float) -> torch.Tensor:
    """Voxel (float64 integer coordinates) of the ray point at depth s: s (B, J), o / d (B, 3) -> (B, J, 3)."""
    x = o[:, None, :] + s[..., None] * d[:, None, :]
    return torch.round((x * 1000.0 + OFF_MM) / posq)


def seg_of(v: torch.Tensor, o: torch.Tensor, d: torch.Tensor, posq: float):
    """Entry / exit depth of the ray in voxels v (B, J, 3), as build_context's voxseg target."""
    vlo = (v * posq - posq / 2 - OFF_MM) / 1000.0
    dd = torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)[:, None, :]
    t1, t2 = (vlo - o[:, None, :]) / dd, (vlo + posq / 1000.0 - o[:, None, :]) / dd
    return torch.minimum(t1, t2).max(2).values, torch.maximum(t1, t2).min(2).values


def log_mass(lw: torch.Tensor, mu: torch.Tensor, sc: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """log of the mixture mass over depth intervals [a, b): lw / mu / sc (B, K) (log weight, mean and scale in log
    depth), a / b (B, J) -> (B, J); -inf for empty intervals. Stable as the model's log_bin_prob."""
    la = torch.log(a.clamp_min(1e-9))[..., None]
    lb = torch.log(b.clamp_min(1e-9))[..., None]
    x = (la - mu[:, None, :]) / sc[:, None, :]
    y = (lb - mu[:, None, :]) / sc[:, None, :]
    lp = y - F.softplus(x) - F.softplus(y) + torch.log(-torch.expm1((x - y).clamp(max=-1e-300)))
    out = torch.logsumexp(lw[:, None, :] + lp, 2)
    return torch.where(b > a, out, torch.full_like(out, -float("inf")))


def probs_from_logmass(lm: torch.Tensor) -> torch.Tensor:
    mx = lm.max(1, keepdim=True).values
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    return torch.exp(lm - mx)


def code_range(cd, mix, o_f, d_f, posq: float, mid_true: torch.Tensor | None) -> torch.Tensor:
    """The voxel along the ray for B points: mix = (log weights, means, scales) in log depth; mid_true (B,) the
    true voxel's mid depth (encoder) or None (decoder). Returns the voxel (B, 3) float64."""
    lw, mu, sc = mix
    B = o_f.shape[0]
    lo = torch.full((B,), S0, dtype=torch.float64)
    hi = torch.full((B,), S1, dtype=torch.float64)
    rate = d_f.abs().sum(1) * 1000.0 / posq                       # voxel crossings per metre
    jj = torch.arange(1, 16, dtype=torch.float64)
    while True:
        act = ((hi - lo) * rate > FINE_N).nonzero().flatten()
        if len(act) == 0:
            break
        l_, h_ = lo[act], hi[act]
        raw = l_[:, None] + (h_ - l_)[:, None] * jj[None] / 16.0
        tin, _ = seg_of(vox_at(raw, o_f[act], d_f[act], posq), o_f[act], d_f[act], posq)
        bnd = torch.cat([l_[:, None], torch.minimum(torch.maximum(tin, l_[:, None]), h_[:, None]), h_[:, None]], 1)
        bnd = torch.cummax(bnd, 1).values
        lm = log_mass(lw[act], mu[act], sc[act], bnd[:, :-1], bnd[:, 1:])
        st = None if mid_true is None else (bnd[:, 1:-1] <= mid_true[act][:, None]).sum(1)
        s = cd.code(cdf_from_probs(probs_from_logmass(lm)), st, "range")
        lo[act] = bnd.gather(1, s[:, None])[:, 0]
        hi[act] = bnd.gather(1, s[:, None] + 1)[:, 0]
    # last stage: all plane crossings inside (lo, hi), per axis
    pts = []
    for ax in range(3):
        da = d_f[:, ax]
        xa, xb = o_f[:, ax] + lo * da, o_f[:, ax] + hi * da
        ga = (torch.minimum(xa, xb) * 1000.0 + OFF_MM) / posq - 0.5
        k0 = torch.floor(ga) - 1
        kk = k0[:, None] + torch.arange(P_AX, dtype=torch.float64)[None]
        plane = ((kk + 0.5) * posq - OFF_MM) / 1000.0
        dd = torch.where(da.abs() < 1e-12, torch.full_like(da, 1e-12), da)
        sp = (plane - o_f[:, ax:ax + 1]) / dd[:, None]
        eps = 1e-12 * hi[:, None].clamp_min(1.0)
        ok = (sp > lo[:, None] + eps) & (sp < hi[:, None] - eps) & (da.abs() >= 1e-12)[:, None]
        pts.append(torch.where(ok, sp, torch.full_like(sp, float("inf"))))
    cr = torch.sort(torch.cat(pts, 1), 1).values
    n_cr = torch.isfinite(cr).sum(1)
    a_ = torch.cat([lo[:, None], cr], 1)
    b_ = torch.cat([cr, hi[:, None]], 1)
    b_ = torch.where(torch.isfinite(b_), b_, hi[:, None].expand_as(b_))
    a_ = torch.minimum(a_, b_)
    n_all = a_.shape[1]
    valid = (torch.arange(n_all)[None] <= n_cr[:, None]) & (b_ - a_ > 1e-12 * hi[:, None].clamp_min(1.0))
    # compact the valid segments to the front
    order = torch.argsort((~valid).to(torch.int64) * n_all + torch.arange(n_all)[None], dim=1)   # unique keys
    a_, b_, valid = a_.gather(1, order), b_.gather(1, order), valid.gather(1, order)
    nv = valid.sum(1)
    lm = log_mass(lw, mu, sc, a_, b_)
    lm = torch.where(valid, lm, torch.full_like(lm, -float("inf")))
    idx_true = None
    if mid_true is not None:
        inside = valid & (a_ <= mid_true[:, None]) & (mid_true[:, None] < b_)
        idx_true = inside.to(torch.int64).argmax(1)
    G = (nv + 15) // 16
    grp = torch.zeros(B, dtype=torch.int64)
    multi = (G > 1).nonzero().flatten()
    if len(multi):
        Gm = int(G[multi].max())
        pm = probs_from_logmass(lm[multi])
        gp = torch.stack([pm[:, 16 * g:16 * (g + 1)].sum(1) for g in range(Gm)], 1)
        gt = None if idx_true is None else idx_true[multi] // 16
        grp[multi] = cd.code(cdf_from_probs(gp), gt, "range")
    need = (nv > 1).nonzero().flatten()
    sel = torch.zeros(B, dtype=torch.int64)
    if len(need):
        g16 = grp[need][:, None] * 16 + torch.arange(16)[None]
        g16c = g16.clamp(max=n_all - 1)
        lmg = lm[need].gather(1, g16c)
        lmg = torch.where(g16 < nv[need][:, None], lmg, torch.full_like(lmg, -float("inf")))
        wt = None if idx_true is None else idx_true[need] - grp[need] * 16
        w = cd.code(cdf_from_probs(probs_from_logmass(lmg)), wt, "range")
        sel[need] = grp[need] * 16 + w
    sa, sb = a_.gather(1, sel[:, None])[:, 0], b_.gather(1, sel[:, None])[:, 0]
    return vox_at((0.5 * (sa + sb))[:, None], o_f, d_f, posq)[:, 0]


# ---------------------------------------------------------------------------------------------- the model
def mixture(model, ctx: dict, t: torch.Tensor):
    """(log weights, means, scales) in log depth and the trunk's hidden state for the rows t, as forward()."""
    x = torch.cat([ctx["f_slot"][t].flatten(1), ctx["f_glob"][t],
                   model.emb(ctx["laser"][t].clamp(0, model.emb.num_embeddings - 1))], 1)
    z = model.mlp(x)
    h = model.head(z).double()
    K = model.K
    logit, dmu, log_s = h[:, :K], h[:, K:2 * K], h[:, 2 * K:]
    mu = ctx["lrhat"][t][:, None] + dmu
    if model.anchors:
        S = model.n_slots + model.n_hyp                   # neighbour components + physical hypotheses (as forward())
        ha = model.anchor_head(z).double()
        okA = ctx["ok"][t] if model.n_hyp == 0 else torch.cat([ctx["ok"][t], ctx["ok_hyp"][t]], 1)
        lsA = ctx["ls_nb"][t] if model.n_hyp == 0 else torch.cat([ctx["ls_nb"][t], ctx["ls_hyp"][t]], 1)
        a_logit = ha[:, :S].masked_fill(~okA, float("-inf"))
        a_mu = lsA + 0.01 * torch.tanh(ha[:, S:2 * S])
        logit = torch.cat([logit, a_logit], 1)
        mu = torch.cat([mu, a_mu], 1)
        log_s = torch.cat([log_s, ha[:, 2 * S:]], 1)
    log_s = log_s.clamp(-14.0, 3.0)
    return (F.log_softmax(logit, 1), mu, torch.exp(log_s)), z


class LatState:
    """Adaptive statistics of the lateral escape, shared by encoder and decoder (integer counts; 2026-12-10). The model's
    15 classes cover -7..7; the escape used to get only the CDF floor (~16 bits) and the magnitude 4 bits per hex digit
    + 4, which put the real lateral cost 0.2-2.7% above the estimate on the test frames (EXP-0167)."""

    def __init__(self):
        self.esc = np.array([[1, 64]] * 3, dtype=np.int64)        # per axis [escapes, symbols] (prior ~1.6%)
        self.mag = np.ones((3, 16), dtype=np.int64)                # per axis, min(|v| - 8, 15)

    def p_esc(self, a: int) -> float:
        e, n = self.esc[a]
        return float(min(max(e / n, 1.0 / 4096), 0.25))

    def update_esc(self, a: int, n_esc: int, n_all: int):
        self.esc[a, 0] += n_esc
        self.esc[a, 1] += n_all
        if self.esc[a, 1] > 65536:
            self.esc[a] = np.maximum(self.esc[a] // 2, 1)


def code_lateral(cd, model, z, lat_f, dvox_true: torch.Tensor | None, st_lat: LatState | None = None) -> torch.Tensor:
    """Lateral correction (B, 3) int64, axes in turn; symbol 15 = escape (|value| > 7) then sign and magnitude. With
    st_lat (the real codec since 2026-12-10) the escape has an adaptive probability (the model's 15 classes are scaled by
    1 - p_esc) and the magnitude an adaptive 16-ary distribution (min(|v| - 8, 15), then the rest in hex digits)."""
    B = z.shape[0]
    hz = model.lat_trunk(torch.cat([z, lat_f.float()], 1))
    cls_list, out = [], torch.zeros(B, 3, dtype=torch.int64)
    for a_ in range(3):
        inp = torch.cat([hz] + [F.one_hot(c, 15).to(hz.dtype) for c in cls_list], 1)
        pr = torch.exp(F.log_softmax(model.lat_heads[a_](inp).double(), 1))
        if st_lat is not None:
            pe = st_lat.p_esc(a_)
            pr = torch.cat([pr * (1.0 - pe), torch.full((B, 1), pe, dtype=torch.float64)], 1)
        st = None
        if dvox_true is not None:
            v = dvox_true[:, a_]
            st = torch.where(v.abs() <= 7, v + 7, torch.full_like(v, 15))
        s = cd.code(cdf_from_probs(pr), st, "lateral")
        esc = (s == 15).nonzero().flatten()
        val = s - 7
        if len(esc):
            vt = None if dvox_true is None else dvox_true[esc, a_]
            sg = None if vt is None else (vt < 0).to(torch.int64)
            sg = cd.code(cdf_from_probs(torch.full((len(esc), 2), 0.5, dtype=torch.float64)), sg, "lateral")
            if st_lat is None:
                mg = code_uint(cd, None if vt is None else vt.abs() - 8, len(esc), "lateral")
            else:
                mt = None if vt is None else (vt.abs() - 8).clamp(max=15)
                m = cd.code(cdf_from_counts(st_lat.mag[a_]).expand(len(esc), -1), mt, "lateral")
                big = (m == 15).nonzero().flatten()
                mg = m.clone()
                if len(big):
                    rest = code_uint(cd, None if vt is None else vt[big].abs() - 23, len(big), "lateral")
                    mg[big] = 15 + rest
                cnt = np.bincount(m.numpy(), minlength=16)
                st_lat.mag[a_] += 24 * cnt
                if st_lat.mag[a_].sum() > 60000:
                    np.maximum(st_lat.mag[a_] // 2, 1, out=st_lat.mag[a_])
            val[esc] = torch.where(sg == 1, -(mg + 8), mg + 8)
        if st_lat is not None:
            st_lat.update_esc(a_, len(esc), B)
        out[:, a_] = val
        cls_list.append((val.clamp(-7, 7) + 7))
    return out


# --------------------------------------------------------------------------------------------- the frame coder
class FrameState:
    """Per-laser arrays of one frame (side information in its float32 form)."""

    def __init__(self, posq, counts, th0_q, a_q, c_q, m, u_list, unit: float | None = None, lead: int | None = None):
        """th0_q / a_q / c_q: int16 codes (quant_side); both sides use their dequantised values. unit (nuScenes, ADR-0016,
        stream "LATN"): the azimuth per firing (float32 side information); u is then in firings and the time of every
        return comes from th0 and u (pcc.lattice.data_nuscenes.sweep_time). None: KITTI (0.09-deg units, file azimuth)."""
        self.posq = float(posq)
        self.K = len(counts)
        self.n = np.asarray(counts, dtype=np.int64)
        self.codes = (np.asarray(th0_q, dtype=np.int16), np.asarray(a_q, dtype=np.int16), np.asarray(c_q, dtype=np.int16))
        self.th0 = self.codes[0].astype(np.float64) * Q_TH0
        self.a = self.codes[1].astype(np.float64) * Q_A
        self.c = self.codes[2].astype(np.float64) * Q_C
        self.m = m.astype(np.float32).astype(np.float64)
        self.u = [np.asarray(x, dtype=np.int64) for x in u_list]
        # lead (2026-12-11): how far past the predicted index the rows above must be decoded (and the local window's
        # end). WIN (18) keeps the original behaviour; the context reads offsets up to +2 around its own prediction,
        # and every laser waits `lead` returns for the one above - 64 x 18 steps of the ~4,000
        self.lead = WIN if lead is None else int(lead)
        self.unit = None if unit is None else float(np.float32(unit))
        un = UNIT if self.unit is None else self.unit
        self.nom = [self.th0[k] + un * self.u[k] for k in range(self.K)]
        self.tt = None
        if self.unit is not None:
            from pcc.lattice.data_nuscenes import sweep_time
            self.tt = [sweep_time(np.full(len(self.u[k]), self.th0[k]), self.u[k].astype(np.float64), self.unit)
                       for k in range(self.K)]
        self.vt = [np.zeros((n, 3), dtype=np.int64) for n in self.n]
        self.vp = [np.zeros((n, 3), dtype=np.int64) for n in self.n]
        self.thd = [np.zeros(n) for n in self.n]
        self.dec = np.zeros(self.K, dtype=np.int64)
        self.fbb = [np.zeros(n, dtype=np.float32) for n in self.n]     # base model's bits per decoded point (HB-114)
        self.done = [np.zeros(n, dtype=bool) for n in self.n]           # decoded flags (sector order, HB-151)
        self.sec = None

    def set_sectors(self, S: int):
        """HB-151: each laser's returns cut into S azimuth sectors (from the nominal azimuth, as build_context), decoded
        as independent chains; the chain of (laser, sector) lists its returns in firing order."""
        self.S = int(S)
        self.sec = [np.clip(np.floor(S * np.mod(self.nom[k] - np.pi, 2 * np.pi) / (2 * np.pi)).astype(np.int64), 0, S - 1)
                    for k in range(self.K)]
        self.chains = [[np.where(self.sec[k] == s_)[0] for s_ in range(S)] for k in range(self.K)]
        self.ptr = np.zeros((self.K, S), dtype=np.int64)

    def cen(self, v: np.ndarray) -> np.ndarray:
        return (v.astype(np.float64) * self.posq - OFF_MM) / 1000.0

    def est_azimuth(self, k: int, i: int) -> float:
        if i == 0:
            return float(self.th0[k])
        if self.sec is not None and not self.done[k][i - 1]:       # a sector's first return: the nominal azimuth
            return float(self.nom[k][i])
        un = UNIT if self.unit is None else self.unit
        return float(self.thd[k][i - 1] + un * (self.u[k][i] - self.u[k][i - 1]))

    def row_window(self, k: int, i: int, o: int) -> tuple[int, int]:
        r = k - o
        c0 = int(np.searchsorted(self.nom[r], self.est_azimuth(k, i)))
        return max(0, c0 - WIN), min(int(self.n[r]), c0 + self.lead)

    def ready(self, k: int, rows: list[int]) -> bool:
        i = int(self.dec[k])
        if i >= self.n[k]:
            return False
        for o in rows:
            if k - o < 0 or self.n[k - o] == 0:
                continue
            if self.dec[k - o] < self.row_window(k, i, o)[1]:
                return False
        return True

    def ready_sector(self, k: int, s: int, rows: list[int]) -> int:
        """The next return of chain (k, s) if the returns of its sector in the rows' windows are decoded, else -1."""
        c = self.chains[k][s]
        if self.ptr[k, s] >= len(c):
            return -1
        i = int(c[self.ptr[k, s]])
        for o in rows:
            r = k - o
            if r < 0 or self.n[r] == 0:
                continue
            lo, hi = self.row_window(k, i, o)
            if hi > lo:
                same = self.sec[r][lo:hi] == s
                if not self.done[r][lo:hi][same].all():
                    return -1
        return i

    def set_thd(self, k: int, i: int):
        """Decoded azimuth of point i on its laser's branch (as build_context: nominal + wrapped difference)."""
        tt = None if self.tt is None else torch.tensor([self.tt[k][i]], dtype=torch.float64)
        q = undo_motion(torch.from_numpy(self.m[None]), torch.from_numpy(self.cen(self.vt[k][i:i + 1])), tt=tt)
        nom = self.nom[k][i]
        self.thd[k][i] = nom + float(wrap_pi(torch.atan2(q[:, 1], q[:, 0]) - nom)[0])


def local_batch(st: FrameState, targets: list[tuple[int, int]], rows: list[int], hist: int = HIST,
                target_decoded: bool = False, with_ids: bool = False):
    """Concatenated local arrays (one fid per target) and the row of each target. hist: previous returns of the laser
    (72 for models with the physical hypotheses: the self-similar copy looks 64 firings back). target_decoded: the target
    enters as its decoded voxel centre (for the base model's bits after decoding, HB-114). with_ids: also the (laser,
    index) of every local row."""
    P, L, U, T0, A, C, FID, tpos, GL, GI, TT = [], [], [], [], [], [], [], [], [], [], []
    pos = 0
    for f, (k, i) in enumerate(targets):
        parts = []
        for o in sorted(rows, reverse=True):
            r = k - o
            if r < 0 or st.n[r] == 0:
                continue
            lo, hi = st.row_window(k, i, o)
            parts.append((r, lo, hi, False))
        parts.append((k, max(0, i - hist), i, False))
        parts.append((k, i, i + 1, True))
        for (r, lo, hi, is_t) in parts:
            nn = hi - lo
            if nn <= 0:
                continue
            P.append(np.zeros((nn, 3)) if (is_t and not target_decoded) else st.cen(st.vt[r][lo:hi]))
            GL.append(np.full(nn, r))
            GI.append(np.arange(lo, hi))
            L.append(np.full(nn, r))
            U.append(st.u[r][lo:hi].astype(np.float64))
            T0.append(np.full(nn, st.th0[r]))
            A.append(np.full(nn, st.a[r]))
            C.append(np.full(nn, st.c[r]))
            FID.append(np.full(nn, f))
            if st.tt is not None:
                TT.append(st.tt[r][lo:hi])
            pos += nn
        tpos.append(pos - 1)
    M = pos
    b = dict(p=torch.from_numpy(np.concatenate(P)), laser=torch.from_numpy(np.concatenate(L).astype(np.int64)),
             u=torch.from_numpy(np.concatenate(U)), th0=torch.from_numpy(np.concatenate(T0)),
             a=torch.from_numpy(np.concatenate(A)), c=torch.from_numpy(np.concatenate(C)),
             fid=torch.from_numpy(np.concatenate(FID).astype(np.int64)),
             m=torch.from_numpy(np.broadcast_to(st.m, (M, 6)).copy()))
    if st.unit is not None:                                  # nuScenes: firing units and side-information times
        b["unit"] = torch.full((M,), st.unit, dtype=torch.float64)
        b["tt"] = torch.from_numpy(np.concatenate(TT))
    if with_ids:
        return b, torch.tensor(tpos, dtype=torch.int64), (np.concatenate(GL), np.concatenate(GI))
    return b, torch.tensor(tpos, dtype=torch.int64)


# ------------------------------------------------------------------------------------ encoder choices (HB-144)
def ray_segments(o_f: torch.Tensor, d_f: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, posq: float):
    """The ray's voxel segments [a, b) between depths lo and hi (B,): (a, b, valid), as code_range's last stage."""
    pts = []
    for ax in range(3):
        da = d_f[:, ax]
        xa, xb = o_f[:, ax] + lo * da, o_f[:, ax] + hi * da
        ga = (torch.minimum(xa, xb) * 1000.0 + OFF_MM) / posq - 0.5
        k0 = torch.floor(ga) - 1
        kk = k0[:, None] + torch.arange(P_AX, dtype=torch.float64)[None]
        plane = ((kk + 0.5) * posq - OFF_MM) / 1000.0
        dd = torch.where(da.abs() < 1e-12, torch.full_like(da, 1e-12), da)
        sp = (plane - o_f[:, ax:ax + 1]) / dd[:, None]
        eps = 1e-12 * hi[:, None].clamp_min(1.0)
        ok = (sp > lo[:, None] + eps) & (sp < hi[:, None] - eps) & (da.abs() >= 1e-12)[:, None]
        pts.append(torch.where(ok, sp, torch.full_like(sp, float("inf"))))
    cr = torch.sort(torch.cat(pts, 1), 1).values
    n_cr = torch.isfinite(cr).sum(1)
    a_ = torch.cat([lo[:, None], cr], 1)
    b_ = torch.cat([cr, hi[:, None]], 1)
    b_ = torch.where(torch.isfinite(b_), b_, hi[:, None].expand_as(b_))
    a_ = torch.minimum(a_, b_)
    valid = (torch.arange(a_.shape[1])[None] <= n_cr[:, None]) & (b_ - a_ > 1e-12 * hi[:, None].clamp_min(1.0))
    return a_, b_, valid


def lat_logp(model, z: torch.Tensor, lat_f: torch.Tensor, dv: torch.Tensor, st_lat: LatState | None) -> torch.Tensor:
    """log2 probability of the lateral corrections dv (R, 3) as code_lateral codes them (an escape: its adaptive
    probability, the sign and ~4 bits of magnitude)."""
    hz = model.lat_trunk(torch.cat([z, lat_f.float()], 1))
    out = torch.zeros(len(dv), dtype=torch.float64)
    prev = []
    for a_ in range(3):
        inp = torch.cat([hz] + [F.one_hot(c, 15).to(hz.dtype) for c in prev], 1)
        lp = F.log_softmax(model.lat_heads[a_](inp).double(), 1)
        v = dv[:, a_]
        cls = v.clamp(-7, 7) + 7
        pe = st_lat.p_esc(a_) if st_lat is not None else 1.0 / 4096
        inr = v.abs() <= 7
        out = out + torch.where(inr, lp.gather(1, cls[:, None])[:, 0] + math.log1p(-pe),
                                torch.full_like(lp[:, 0], math.log(pe) - 5.0 * math.log(2.0)))
        prev.append(cls)
    return out / math.log(2.0)


class FreeState:
    """The encoder's view of the frame's voxel set: how many returns currently land in each voxel."""

    def __init__(self, p_true: list[np.ndarray], posq: float):
        v = np.concatenate([np.round((p * 1000.0 + OFF_MM) / posq).astype(np.int64) for p in p_true if len(p)])
        keys, cnt = np.unique(self.pack(v), return_counts=True)
        self.count = dict(zip(keys.tolist(), cnt.tolist()))
        self.moved = 0
        self.resplit = 0

    @staticmethod
    def pack(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.int64)
        return (v[..., 0] << 42) | (v[..., 1] << 21) | v[..., 2]


def choose_symbols(model, fs: FreeState, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, mid_true, ne, posq,
                   lat_state, win: float = 8.0):
    """Encoder only (HB-144): rewrite (vp_t, vt_true, mid_true) of the targets ne in place - the cheapest split of each
    return's voxel into (ray voxel, lateral correction) near the true projection, or, when another return also covers
    its voxel, any voxel of the frame's set on its ray with lateral 0. Costs: the model's range mass (log2; the
    normaliser is the same for all options of a return) + the lateral log2 probability."""
    if len(ne) == 0:
        return
    lw, mu, sc = (x[ne] for x in mix)
    of, df = o_f[ne], d_f[ne]
    w = win * posq / 1000.0
    lo = (s_f[ne] - w).clamp(min=S0)
    hi = (s_f[ne] + w).clamp(max=S1)
    a_, b_, valid = ray_segments(of, df, lo, hi, posq)
    B, C = a_.shape
    mid = 0.5 * (a_ + b_)
    r = vox_at(mid, of, df, posq)                                          # (B, C, 3) candidate ray voxels
    lm = log_mass(lw, mu, sc, a_, b_) / math.log(2.0)
    lm = torch.where(valid, lm, torch.full_like(lm, -float("inf")))
    vt = vt_true[ne]
    rk = FreeState.pack(r.to(torch.int64).numpy())
    in_set = np.array([k in fs.count for k in rk.reshape(-1).tolist()], dtype=bool).reshape(B, C)
    # lateral features of each candidate, as code_geometry: the segment middle's position in its voxel, its depth
    pos = of[:, None, :] + mid[..., None] * df[:, None, :]
    frac = ((pos * 1000.0 + OFF_MM) / posq - r).clamp(-1, 1)
    smid = mid.clamp_min(0.5)
    base = lat_base[ne]                                                    # (B, 12): frac 3 | |d| 3 | log smid | rest 5
    lf = torch.cat([frac, base[:, None, 3:6].expand(B, C, 3), (torch.log(smid) / 4.0)[..., None],
                    base[:, None, 7:].expand(B, C, base.shape[1] - 7)], 2)
    zz = z[ne][:, None, :].expand(B, C, z.shape[1]).reshape(B * C, -1)
    lf = lf.reshape(B * C, -1)
    dv_keep = (vt[:, None, :] - r).to(torch.int64)                         # same voxel, another split
    lp_keep = lat_logp(model, zz, lf, dv_keep.reshape(-1, 3), lat_state).view(B, C)
    lp_zero = lat_logp(model, zz, lf, torch.zeros(B * C, 3, dtype=torch.int64), lat_state).view(B, C)
    small = dv_keep.abs().max(2).values <= 7
    inf = torch.full_like(lm, float("inf"))
    cost_keep = torch.where(valid & small, -(lm + lp_keep), inf)
    cost_move = torch.where(valid & torch.from_numpy(in_set), -(lm + lp_zero), inf)
    vt_key = FreeState.pack(vt.to(torch.int64).numpy())
    for j in range(B):
        g = int(ne[j])
        is_true = ((r[j] == vp_t[g][None]).all(1) & valid[j]).nonzero().flatten()
        if len(is_true) == 0:
            continue                                                       # keep the true split (not enumerated)
        c_true = float(cost_keep[j, is_true[0]])
        jk = int(cost_keep[j].argmin())
        best, kind, c = float(cost_keep[j, jk]), "keep", jk
        if fs.count.get(int(vt_key[j]), 0) >= 2:
            jm = int(cost_move[j].argmin())
            if float(cost_move[j, jm]) < best:
                best, kind, c = float(cost_move[j, jm]), "move", jm
        if not (np.isfinite(best) and best < c_true - 1e-9):
            continue
        rv = r[j, c]
        if kind == "move" and int(rk[j, c]) != int(vt_key[j]):
            fs.count[int(vt_key[j])] -= 1
            fs.count[int(rk[j, c])] += 1
            vt_true[g] = rv
            fs.moved += 1
        else:
            fs.resplit += 1
        vp_t[g] = rv
        mid_true[g] = mid[j, c]


def code_geometry(cd, model, kw: dict, st: FrameState, p_true: list[np.ndarray] | None, stats: dict, fb=None,
                  free: bool = False):
    """fb: (base model, its context kw) for the neighbour-surprise feature (HB-114, decodable form: the base model's bits
    of every point from its decoded voxel centre, stored after the point is decoded). free (encoder only, HB-144): the
    encoder's choices of the module docstring."""
    rows = [o for o, _ in kw["rows_above"]]
    hist = 72 if (kw.get("hyp") or kw.get("selfsim")) else HIST
    lat_state = LatState()
    fs = FreeState(p_true, st.posq) if (free and p_true is not None) else None
    posq = st.posq
    n_steps = 0
    t_start = time.perf_counter()
    S = int(kw.get("sectors", 0) or 0)
    if S > 1:                                      # HB-151: S independent chains per laser, all advanced each step
        st.set_sectors(S)
    n_done = 0
    while n_done < int(st.n.sum()):
        if stats.get("progress") and n_steps % 500 == 0:
            print(f"  [{stats['progress']}] step {n_steps}: {n_done} / {int(st.n.sum())} points, "
                  f"{time.perf_counter() - t_start:.0f} s", flush=True)
        if S > 1:
            targets = []
            for k in range(st.K):
                for s_ in range(S):
                    i_ = st.ready_sector(k, s_, rows)
                    if i_ >= 0:
                        targets.append((k, i_))
        else:
            targets = [(k, int(st.dec[k])) for k in range(st.K) if st.ready(k, rows)]
        assert targets, "wavefront deadlock"
        n_steps += 1
        b, tpos, (gl, gi) = local_batch(st, targets, rows, hist, with_ids=True)
        with torch.no_grad():
            ctx = build_context(b, posq, **kw, return_internal=True)
            if fb is not None:                     # the neighbours' stored base bits as one more slot feature
                nb_ = ctx["nb"].numpy()
                Mloc = len(gl)
                inside = nb_ < Mloc
                nbc = np.clip(nb_, 0, Mloc - 1)
                vals = np.array([st.fbb[r][j] for r, j in zip(gl, gi)], dtype=np.float32)[nbc]
                f = np.where(ctx["ok"].numpy() & inside, np.clip(vals / 8.0, 0, 4), 0.0).astype(np.float32)
                ctx = dict(ctx)
                ctx["f_slot"] = torch.cat([ctx["f_slot"], torch.from_numpy(f)[..., None]], 2)
            mix, z = mixture(model, ctx, tpos)
            it = ctx["int"]
            o_f, d_f, spread = it["o_f"][tpos], it["d_f"][tpos], it["spread"][tpos]
            mid_true = vt_true = None
            if p_true is not None:
                pt = torch.from_numpy(np.stack([p_true[k][i] for k, i in targets]))
                if kw.get("split", "point") == "center":      # HB-145: the voxel centre's projection (as training)
                    s_f = (((torch.round((pt * 1000.0 + OFF_MM) / posq) * posq - OFF_MM) / 1000.0 - o_f) * d_f).sum(1)
                else:
                    s_f = ((pt - o_f) * d_f).sum(1)
                vp_t = vox_at(s_f[:, None], o_f, d_f, posq)[:, 0]
                tin, tout = seg_of(vp_t[:, None], o_f, d_f, posq)
                mid_true = 0.5 * (tin[:, 0] + tout[:, 0])
                vt_true = torch.round((pt * 1000.0 + OFF_MM) / posq)
            # escape (2026-12-09): a point the predicted ray cannot reach (behind its apex or beyond S1 - 4 of 2.8 M
            # test points, a frame whose laser split merged two lasers - or a degenerate segment) is sent as its raw
            # voxel; the flag costs ~3.5e-4 bit for the others (16-symbol CDF floor)
            B = len(targets)
            esc_t = None
            if p_true is not None:
                esc_t = ~((s_f >= S0) & (s_f < S1) & (tout[:, 0] - tin[:, 0] > 1e-9) & torch.isfinite(mid_true))
                esc_t = esc_t.to(torch.int64)
            if fs is not None:
                dprev0 = torch.zeros(B, 3, dtype=torch.float64)
                okp0 = torch.zeros(B, dtype=torch.float64)
                for j, (k, i) in enumerate(targets):
                    if i > 0:
                        dprev0[j] = torch.from_numpy((st.vt[k][i - 1] - st.vp[k][i - 1]).clip(-1, 1).astype(np.float64))
                        okp0[j] = 1.0
                z0 = torch.zeros(B, 1, dtype=torch.float64)
                lat_base = torch.cat([z0, z0, z0, d_f.abs(), z0, dprev0, okp0[:, None], spread[:, None]], 1)
                choose_symbols(model, fs, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, mid_true,
                               (esc_t == 0).nonzero().flatten(), posq, lat_state)
            esc = cd.code(ESC_CDF.expand(B, -1), esc_t, "range").bool()
            ne = (~esc).nonzero().flatten()
            vp = torch.zeros(B, 3, dtype=torch.float64)
            if len(ne):
                mix_ne = tuple(x[ne] for x in mix)
                vp[ne] = code_range(cd, mix_ne, o_f[ne], d_f[ne], posq, None if mid_true is None else mid_true[ne])
            ei = esc.nonzero().flatten()
            for ax in range(3):
                if len(ei):
                    v = None if vt_true is None else vt_true[ei, ax].to(torch.int64)
                    vp[ei, ax] = code_uint(cd, v, len(ei), "range").double()
            if p_true is not None:
                assert torch.equal(vp[ne], vp_t[ne]), "range coding did not recover the ray voxel"
            stats["escapes"] = stats.get("escapes", 0) + len(ei)
            tin, tout = seg_of(vp[:, None], o_f, d_f, posq)
            tin, tout = tin[:, 0], tout[:, 0]
            mid = o_f + (0.5 * (tin + tout))[:, None] * d_f
            frac = ((mid * 1000.0 + OFF_MM) / posq - vp).clamp(-1, 1)
            dprev = torch.zeros(len(targets), 3, dtype=torch.float64)
            okp = torch.zeros(len(targets), dtype=torch.float64)
            for j, (k, i) in enumerate(targets):
                if i > 0:
                    dprev[j] = torch.from_numpy((st.vt[k][i - 1] - st.vp[k][i - 1]).clip(-1, 1).astype(np.float64))
                    okp[j] = 1.0
            smid = (0.5 * (tin + tout)).clamp_min(0.5)
            lat_f = torch.cat([frac, d_f.abs(), torch.log(smid)[:, None] / 4.0, dprev, okp[:, None],
                               spread[:, None]], 1)
            dv = torch.zeros(B, 3, dtype=torch.int64)
            if len(ne):
                dv_true = None if vt_true is None else (vt_true[ne] - vp[ne]).to(torch.int64)
                dv[ne] = code_lateral(cd, model, z[ne], lat_f[ne], dv_true, lat_state)
        vt = vp.to(torch.int64) + dv
        for j, (k, i) in enumerate(targets):
            st.vp[k][i] = vp[j].to(torch.int64).numpy()
            st.vt[k][i] = vt[j].numpy()
            st.set_thd(k, i)
        if fb is not None:                         # the base model's bits of the points just decoded (their voxels)
            base, bkw = fb
            bb, btpos = local_batch(st, targets, rows, hist, target_decoded=True)
            with torch.no_grad():
                bits_b = base(build_context(bb, posq, **bkw)).float()[btpos].numpy()
            for j, (k, i) in enumerate(targets):
                st.fbb[k][i] = bits_b[j]
        for (k, i) in targets:
            st.done[k][i] = True
            if S > 1:
                st.ptr[k, int(st.sec[k][i])] += 1
            else:
                st.dec[k] += 1
        n_done += len(targets)
    stats["steps"] = n_steps
    if fs is not None:
        stats["moved"], stats["resplit"] = fs.moved, fs.resplit


# ------------------------------------------------------------------------------------------------- entry points
def header_bytes(st: FrameState, magic: bytes = MAGIC) -> bytes:
    h = magic + struct.pack("<HB", int(round(st.posq)), st.K)
    h += struct.pack(f"<{st.K}H", *[int(x) for x in st.n])
    for arr in st.codes:
        h += np.asarray(arr, dtype="<i2").tobytes()
    h += np.asarray(st.m, dtype=np.float32).tobytes()
    if st.unit is not None:                                  # LATN: the azimuth per firing
        h += struct.pack("<f", st.unit)
    return h


def encode(model, kw: dict, b: dict, posq: float, fb=None, free: bool = False, lead: int | None = None) -> tuple[bytes, dict]:
    """b: one frame from LatticeFrames (p, laser, u, th0, m, a, c). Returns the bitstream and statistics. free: the
    encoder's choices (HB-144; same decoder)."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    p = b["p"].numpy()
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    counts = [int((laser == k).sum()) for k in range(K)]
    idx = [np.where(laser == k)[0] for k in range(K)]
    th0 = np.array([b["th0"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    a = np.array([b["a"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    c = np.array([b["c"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    m = b["m"].numpy()[0]
    u_list = [b["u"].numpy()[ix].astype(np.int64) for ix in idx]
    unit = float(b["unit"].numpy()[0]) if "unit" in b else None       # nuScenes (ADR-0016): stream LATN
    st = FrameState(posq, counts, *quant_side(th0, a, c), m, u_list, unit=unit, lead=lead)
    # step classes: LAT3 (cross-laser beat) unless LAT2's contexts are cheaper on this frame (2 of 20 dev frames, many
    # gaps); the magic tells the decoder which - no extra bits. nuScenes: firing units, no beat - LAT2 only
    a0 = start_units(st.codes[0])
    trial2, trial3 = Enc(), Enc()
    cd = Enc()
    if unit is not None:                       # nuScenes: the return mask with the vertical edges (HB-152)
        code_steps_mask(cd, u_list, counts, mask_offsets(st.th0, st.unit))
        lat3 = False
    else:
        code_steps(trial2, u_list, counts)
        code_steps_xl(trial3, u_list, counts, a0)
        lat3 = trial3.bits["steps"] < trial2.bits["steps"]
        if lat3:
            code_steps_xl(cd, u_list, counts, a0)
        else:
            code_steps(cd, u_list, counts)
    stats: dict = {"progress": "enc"}
    code_geometry(cd, model, kw, st, [p[ix] for ix in idx], stats, fb, free=free)
    payload = cd.finish()
    head = header_bytes(st, b"LATN" if unit is not None else (b"LAT3" if lat3 else b"LAT2"))
    stream = head + struct.pack("<I", len(payload)) + payload
    stats.update(bytes=len(stream), header_bytes=len(head) + 4, payload_bytes=len(payload), n=len(p), lat3=lat3,
                 steps_lat2_bits=trial2.bits.get("steps"), steps_lat3_bits=trial3.bits.get("steps"),
                 est_bits=dict(cd.bits), enc_s=time.perf_counter() - t0)
    return stream, stats


def decode(model, kw: dict, stream: bytes, fb=None, lead: int | None = None) -> tuple[np.ndarray, dict]:
    """-> decoded voxels (N, 3) int64 in coding order (laser by laser), statistics."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    assert stream[:4] in (b"LAT2", b"LAT3", b"LATN")
    lat3 = stream[:4] == b"LAT3"
    latn = stream[:4] == b"LATN"
    posq, K = struct.unpack_from("<HB", stream, 4)
    off = 7
    counts = list(struct.unpack_from(f"<{K}H", stream, off))
    off += 2 * K
    arrs = []
    for _ in range(3):
        arrs.append(np.frombuffer(stream, dtype="<i2", count=K, offset=off).astype(np.int16))
        off += 2 * K
    m = np.frombuffer(stream, dtype=np.float32, count=6, offset=off).astype(np.float64)
    off += 24
    unit = None
    if latn:
        (unit,) = struct.unpack_from("<f", stream, off)
        off += 4
    (n_pay,) = struct.unpack_from("<I", stream, off)
    off += 4
    cd = Dec(stream[off:off + n_pay])
    if latn:                                   # the return mask; th0 / unit as the encoder dequantised them
        th0d = np.asarray(arrs[0], dtype=np.int16).astype(np.float64) * Q_TH0
        u_list = code_steps_mask(cd, None, counts, mask_offsets(th0d, float(np.float32(unit))))
    else:
        u_list = code_steps_xl(cd, None, counts, start_units(arrs[0])) if lat3 else code_steps(cd, None, counts)
    st = FrameState(posq, counts, arrs[0], arrs[1], arrs[2], m, u_list, unit=unit, lead=lead)
    stats: dict = {"progress": "dec"}
    code_geometry(cd, model, kw, st, None, stats, fb)
    vox = np.concatenate([st.vt[k] for k in range(K)])
    stats["dec_s"] = time.perf_counter() - t0
    return vox, stats
