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

import copy
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path
from pcc.lattice.context import UNIT, build_context, geo_error, head_range, prev_placement, undo_motion, with_tiling
from pcc.lattice.model import MSG_G, OFF_MM, log_bin_prob, msg_groups, wrap_pi
from pcc.lattice.data import h_offsets

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # deterministic cuBLAS for the device path

S0, S1 = 0.02, 200.0           # the coded interval along every ray (m)
FINE_N = 48                    # refine by 16 parts while the interval holds more voxels than this (estimate)
P_AX = 64                      # plane crossings enumerated per axis in the last stage
HIST = 40                      # previous returns of the laser in the local array (Kalman window 32, median 8)
WIN = 18                       # row window half-width (points) around the predicted azimuth's insertion index
MAGIC = b"LAT3"                # LAT2 streams (step classes by code_steps) still decode
Q_TH0, Q_A, Q_C = 2 * math.pi / 65536, 2e-5, 1e-5


def side_scales(a: np.ndarray, c: np.ndarray) -> tuple[int, int]:
    """Per-frame scale exponents of the cone codes (2026-12-17): the step of a / c doubles until the frame's largest
    value fits int16. At highway speed (sequence 21: 1,969 of 2,721 scans) the cone fit of a laser can reach
    |c| = 1.2 m and a = -0.68, beyond the int16 range of the fixed steps (0.33 m, 0.66): the clipped cone sent the
    predicted rays of that laser off and tripled the lateral bits of such a frame (EXP-0192 real coder, 21/000500,
    posQ 16: lateral 1.56 against the model's 0.54 bit / point). 0 for every other frame (the steps as before)."""
    def k_(v, q):
        mx = float(np.max(np.abs(v))) if len(v) else 0.0
        k = 0
        while mx / (q * 2 ** k) > 32767 and k < 15:
            k += 1
        return k
    return k_(np.nan_to_num(a), Q_A), k_(np.nan_to_num(c), Q_C)


def quant_side(th0: np.ndarray, a: np.ndarray, c: np.ndarray, ka: int = 0, kc: int = 0):
    """int16 codes of the per-laser side information (a / c with the steps Q_A 2^ka, Q_C 2^kc, side_scales)."""
    return (np.clip(np.round(np.angle(np.exp(1j * th0)) / Q_TH0), -32768, 32767).astype(np.int16),
            np.clip(np.round(a / (Q_A * 2 ** ka)), -32768, 32767).astype(np.int16),
            np.clip(np.round(c / (Q_C * 2 ** kc)), -32768, 32767).astype(np.int16))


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


# 2026-12-22 (decode speed): the rows-above window placement in one vectorised search per call instead of a loop over
# rows and sector chains (dec_c0 was ~45% of a tiled decode: 106k calls). "1" (default since 2026-12-22 14h, after the
# checks below): vectorised; "0": the loop; "check": both, asserting the same indices. The same comparisons, so the
# streams are unchanged: byte-identical in tests/test_vec_windows.py (tiled / untiled decoded-azimuth windows, nominal
# windows) and with "check" on full frames (KITTI 08 / 002000 with F2's 0258, nuScenes val with 0243 and LATM).
# CPU decode of 08 / 002000 (0258, posQ 16): 37.2 -> 25.7 s.
VEC_WINDOWS = os.environ.get("PCC_VEC_WINDOWS", "1")


def bsearch_rows(A: np.ndarray, rows: np.ndarray, x: np.ndarray, nvalid: np.ndarray) -> np.ndarray:
    """np.searchsorted(A[rows[i], :nvalid[rows[i]]], x[i]) (side left) for every i at once: A's rows sorted ascending
    over their first nvalid entries and padded with +inf. The same comparisons as numpy; a NaN key counts the whole
    valid prefix, as numpy's searchsorted does."""
    n = len(x)
    W = A.shape[1]
    lo = np.zeros(n, dtype=np.int64)
    hi = np.full(n, W, dtype=np.int64)
    while True:
        act = lo < hi
        if not act.any():
            break
        mid = (lo + hi) >> 1
        go = act & (A[rows, np.minimum(mid, W - 1)] < x)
        lo = np.where(go, mid + 1, lo)
        hi = np.where(act & ~go, mid, hi)
    lo = np.minimum(lo, nvalid[rows])
    nan = np.isnan(x)
    if nan.any():
        lo[nan] = nvalid[rows[nan]]
    return lo


# --------------------------------------------------------------------------------------------- coder wrappers
_LAT_AC = None


def lat_ac():
    """The lattice codec's coder (C++, JIT-compiled once): the upstream 16-bit arithmetic coder, byte-identical, with
    the step-class coders in C++ (src/pcc/coding/csrc/lattice_ac.cpp, 2026-12-11)."""
    global _LAT_AC
    if _LAT_AC is None:
        from torch.utils.cpp_extension import load
        src = Path(__file__).resolve().parents[1] / "coding" / "csrc" / "lattice_ac.cpp"
        _LAT_AC = load(name="pcc_lattice_ac", sources=[str(src)], extra_cflags=["-O3"], with_cuda=False, verbose=False)
    return _LAT_AC


class Enc:
    def __init__(self):
        self.e = lat_ac().ArithmeticEncoder16()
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
        self.d = lat_ac().ArithmeticDecoder16()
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
def _steps_cpp(cd, kind: str, u_list, counts, aux, R: int = 6):
    """The C++ step coders on the coder objects of Enc / Dec (the same symbols and adaptation as the Python versions
    below, which stay as the reference: tests/test_lattice_codec.py::test_steps_cpp_identical)."""
    counts = [int(c) for c in counts]
    aux = [int(a) for a in aux]
    if isinstance(cd, Enc):
        bits = lat_ac().encode_steps(cd.e, kind, [torch.from_numpy(np.asarray(u, dtype=np.int64)) for u in u_list],
                                     counts, aux, R)
        cd.bits["steps"] = cd.bits.get("steps", 0.0) + bits
        return [np.asarray(u, dtype=np.int64) for u in u_list]
    return [t.numpy() for t in lat_ac().decode_steps(cd.d, kind, counts, aux, R)]


def code_steps(cd, u_list: list[np.ndarray] | None, counts: list[int]) -> list[np.ndarray]:
    """LAT2 step classes (code_steps_py in C++)."""
    if isinstance(cd, (Enc, Dec)):
        return _steps_cpp(cd, "lat2", u_list, counts, [])
    return code_steps_py(cd, u_list, counts)


def code_steps_xl(cd, u_list: list[np.ndarray] | None, counts: list[int], a0: list[int], R: int = 6) -> list[np.ndarray]:
    """LAT3 step classes (code_steps_xl_py in C++)."""
    if isinstance(cd, (Enc, Dec)):
        return _steps_cpp(cd, "lat3", u_list, counts, a0, R)
    return code_steps_xl_py(cd, u_list, counts, a0, R)


def code_steps_mask(cd, u_list: list[np.ndarray] | None, counts: list[int], f0: np.ndarray,
                    prev: dict | None = None) -> list[np.ndarray]:
    """LATN return masks (code_steps_mask_py in C++); prev (HB-208, stream LATM): the previous sweep's masks."""
    if isinstance(cd, (Enc, Dec)):
        if prev is None:
            return _steps_cpp(cd, "mask", u_list, counts, f0)
        return _steps_cpp(cd, "maskt", u_list, counts, pack_prev_masks(f0, prev, len(counts)))
    return code_steps_mask_py(cd, u_list, counts, f0, prev)


def prev_mask_bits(prev: dict, K: int) -> list[np.ndarray]:
    """HB-208: the previous sweep's return masks per laser (bits from its first return to its last), from its decoded
    u lists (prev["u"]); lasers beyond its K: empty."""
    out = []
    for k in range(K):
        u = np.asarray(prev["u"][k], dtype=np.int64) if k < len(prev["u"]) else np.zeros(0, dtype=np.int64)
        b_ = np.zeros(int(u[-1]) + 1 if len(u) else 0, dtype=np.int64)
        b_[u] = 1
        out.append(b_)
    return out


def pack_prev_masks(f0: np.ndarray, prev: dict, K: int) -> list[int]:
    """The C++ coder's aux for kind "maskt": f0 (K) | shift | f0_prev (K) | len (K) | bits."""
    bits = prev_mask_bits(prev, K)
    f0p = [int(prev["f0"][k]) if k < len(prev["f0"]) else 0 for k in range(K)]
    aux = [int(x) for x in f0[:K]] + [int(prev.get("shift", 0))] + f0p + [len(x) for x in bits]
    for x in bits:
        aux += [int(v) for v in x]
    return aux


def code_steps_py(cd, u_list: list[np.ndarray] | None, counts: list[int]) -> list[np.ndarray]:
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


def code_steps_mask_py(cd, u_list: list[np.ndarray] | None, counts: list[int], f0: np.ndarray,
                       prev: dict | None = None) -> list[np.ndarray]:
    """nuScenes (LATN, HB-152, 2026-12-11): per laser the return mask over its firings from the first scene return
    until counts[k] returns; context = (the laser's two previous bits, the laser above's bit at the same firing and at
    the next one - the acquisition graph's vertical edges, aligned by f0 - and the laser group). Adaptive counts.
    prev (HB-208, 2026-12-21, stream LATM): dict(f0, u, shift) of the previous sweep (its decoded masks, a 20 Hz
    stream) - the context adds its bits at the same firing and the next one (the temporal edges), aligned by the two
    sweeps' f0 and the firing shift."""
    cnt: dict = {}
    out, masks = [], []
    pb = None if prev is None else prev_mask_bits(prev, len(counts))
    shift = 0 if prev is None else int(prev.get("shift", 0))

    def pat(k, ix):
        x = pb[k]
        return int(x[ix]) if 0 <= ix < len(x) else 2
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
            if pb is not None:
                ix = int(f0[k]) + j - shift - (int(prev["f0"][k]) if k < len(prev["f0"]) else 0)
                ctx = ctx + (pat(k, ix), pat(k, ix + 1))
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


def code_steps_xl_py(cd, u_list: list[np.ndarray] | None, counts: list[int], a0: list[int], R: int = 6) -> list[np.ndarray]:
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


def unit_positions(p: np.ndarray, idx: list[np.ndarray], m: np.ndarray) -> list[np.ndarray]:
    """Continuous 0.09-deg unit positions of each laser's returns from its first one: the sensor-frame azimuths of
    data.frame_inputs before its rounding (encoder only)."""
    from pcc.lattice.sensor import tproxy as tproxy_np, undo_motion as undo_motion_np
    q = undo_motion_np(m, p, tproxy_np(np.arctan2(p[:, 1], p[:, 0])))
    th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
    out = []
    for ix in idx:
        tk = np.unwrap(th[ix]) if len(ix) else np.zeros(0)
        out.append((tk - tk[0]) / UNIT if len(ix) else tk)
    return out


def _sym_bits(c: np.ndarray, s: int) -> float:
    """Code length of symbol s under cdf_from_counts(c)."""
    cum = np.concatenate([[0], np.cumsum(c)]).astype(np.int64)
    cdf = (cum * (65536 - 16)) // int(cum[-1]) + np.arange(17)
    cdf[16] = 65536
    return 16.0 - math.log2(int(cdf[s + 1] - cdf[s]))


def cands_abs(uc: list[np.ndarray], slack: list[np.ndarray]):
    """HB-177 candidates: the units within 0.5 + slack of the continuous position (above the previous unit); err =
    distance to it."""
    def cand(k, j, up):
        x, d = float(uc[k][j]), 0.5 + float(slack[k][j])
        lo, hi = max(math.ceil(x - d - 1e-9), up + 1), math.floor(x + d + 1e-9)
        vs = list(range(lo, hi + 1)) or [max(up + 1, int(round(x)))]
        return [(v, abs(v - x)) for v in vs]
    return cand


def cands_rel(ut: list[np.ndarray], allow: list[np.ndarray]):
    """HB-177 candidates: +-1 of the data's unit where allow (else the unit itself), above the previous unit; err =
    distance to the data's unit (ties keep it)."""
    def cand(k, j, up):
        t = int(ut[k][j])
        vs = [v for v in ((t - 1, t, t + 1) if allow[k][j] else (t,)) if v > up] or [max(up + 1, t)]
        return [(v, abs(v - t)) for v in vs]
    return cand


def lat3_choose(cand, counts: list[int], a0: list[int], R: int = 6) -> tuple[list[np.ndarray], float]:
    """HB-177: the LAT3 step coder (code_steps_xl_py) run by the encoder with a choice per return: among cand(k, j,
    previous unit) -> [(unit, err)], the cheapest symbol under the coder's current counts, ties to the smaller err.
    Returns the chosen units per laser and their LAT3 bits (the coder then codes them as usual; any increasing units
    decode)."""
    cnt_l = np.ones((16, 16, 16), dtype=np.int64)
    cnt_x = np.ones((23, 5, 16), dtype=np.int64)
    evs: list[np.ndarray] = []
    out, bits = [], 0.0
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
            up = int(u[j - 1])
            best_n, best_key = None, None
            for v, err in cand(k, j, up):
                n = v - up
                b = _sym_bits(c, min(n, 16) - 1) + (4.0 * (1 + max(1, math.ceil(math.log2(n - 15) / 4))) if n >= 16 else 0.0)
                key = (round(b, 9), err)
                if best_key is None or key < best_key:
                    best_n, best_key = n, key
            n_j = best_n
            s = min(n_j, 16) - 1
            bits += best_key[0]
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
    return out, bits


def choose_units(p: np.ndarray, idx: list[np.ndarray], m: np.ndarray, counts: list[int], a0: list[int], units: dict,
                 posq: float, u_list: list[np.ndarray] | None = None) -> list[np.ndarray]:
    """HB-177 (2026-12-19): the encoder's units (the acquisition graph's node positions along the azimuth). The decoder
    needs only the voxel set, so any increasing unit sequence is a valid stream; a return's ray is aimed from its unit.
    units {"mode": "round"}: each return at the unit nearest its azimuth (counted from its laser's first return; the
    data's u sums rounded differences and drifts - ~14 mrad rms at the chain heads, HB-169); {"mode": "free", "delta":
    d} or {"mode": "free", "beta": b[, "max": m]}: lat3_choose with the slack d, or b * posQ / (range * UNIT) per return
    (at most m, default 0.5); {"mode": "rel", "beta": b}: +-1 of the data's units u_list where range * UNIT <= b * posQ
    (the first pass: these keep the cross-laser beat that makes the data's units cheap, HB-137)."""
    mode = units.get("mode", "round")
    r = np.linalg.norm(p, axis=1)
    if mode == "rel":
        allow = [r[ix] * 1000.0 * UNIT <= float(units.get("beta", 0.5)) * posq for ix in idx]
        return lat3_choose(cands_rel(u_list, allow), counts, a0)[0]
    uc = unit_positions(p, idx, m)
    if mode == "round":
        return [np.maximum.accumulate(np.round(x).astype(np.int64) - np.arange(len(x))) + np.arange(len(x)) for x in uc]
    assert mode == "free", f"units mode {mode}"
    if "beta" in units:
        slack = [np.clip(float(units["beta"]) * posq / (np.maximum(r[ix], 0.5) * 1000.0 * UNIT), 0.0,
                         float(units.get("max", 0.5))) for ix in idx]
    else:
        slack = [np.full(len(ix), float(units.get("delta", 0.2))) for ix in idx]
    return lat3_choose(cands_abs(uc, slack), counts, a0)[0]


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


def log_mass_bnd(lw: torch.Tensor, mu: torch.Tensor, sc: torch.Tensor, bnd: torch.Tensor) -> torch.Tensor:
    """log of the mixture mass over the J contiguous depth intervals between the J + 1 boundaries bnd (B, J + 1)
    (2026-12-15): the mixture's CDF at each boundary - its survival function where the CDF is above 1/2, for the
    relative precision of the upper tail - and the differences. Equal to log_mass up to ~1e-11 relative wherever the
    mass is above 1e-6 (smaller masses only meet the CDF floor), 3-4x faster on the CPU (one logistic per boundary and
    component instead of two softplus, an expm1 and a logsumexp per interval and component). -inf for empty
    intervals."""
    z = (torch.log(bnd.clamp_min(1e-9))[..., None] - mu[:, None, :]) / sc[:, None, :]
    w = torch.exp(lw)[:, None, :]
    Fc = (w * torch.sigmoid(z)).sum(2)
    Sc = (w * torch.sigmoid(-z)).sum(2)
    m = torch.where(Fc[:, 1:] > 0.5, Sc[:, :-1] - Sc[:, 1:], Fc[:, 1:] - Fc[:, :-1]).clamp_min(0.0)
    return torch.where(bnd[:, 1:] > bnd[:, :-1], torch.log(m), torch.full_like(m, -float("inf")))


def _lm_bnd(mix, rows: torch.Tensor | None, bnd: torch.Tensor) -> torch.Tensor:
    """log_mass_bnd of the mixture's rows (None: all) over contiguous intervals, where the mixture lives; on the CPU."""
    lw, mu, sc = mix
    dev = lw.device
    if rows is not None:
        r = rows.to(dev)
        lw, mu, sc = lw[r], mu[r], sc[r]
    return log_mass_bnd(lw, mu, sc, bnd.to(dev)).cpu()


def probs_from_logmass(lm: torch.Tensor) -> torch.Tensor:
    mx = lm.max(1, keepdim=True).values
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    return torch.exp(lm - mx)


def _lm(mix, rows: torch.Tensor | None, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """log_mass of the mixture's rows (None: all) over [a, b), computed where the mixture lives (the device path,
    2026-12-11); the result on the CPU."""
    lw, mu, sc = mix
    dev = lw.device
    if rows is not None:
        r = rows.to(dev)
        lw, mu, sc = lw[r], mu[r], sc[r]
    return log_mass(lw, mu, sc, a.to(dev), b.to(dev)).cpu()


def code_range(cd, mix, o_f, d_f, posq: float, mid_true: torch.Tensor | None, rw: tuple | None = None) -> torch.Tensor:
    """The voxel along the ray for B points: mix = (log weights, means, scales) in log depth; mid_true (B,) the
    true voxel's mid depth (encoder) or None (decoder). Returns the voxel (B, 3) float64.
    rw (HB-221, 2026-12-23): (model, z, lat_rest, M) - in the last stage, the M most likely segments of each point get
    their mass times their canonical lateral mass Z (canon_logz; lat_rest = the lateral features after frac and
    log depth: |d|, the previous return's correction and flag, the spread)."""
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
        lm = _lm_bnd(mix, act, bnd)                   # contiguous: the CDF at the boundaries (2026-12-15)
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
    # 2026-12-11: only the first max(nv) columns can hold a valid segment (the masses of the rest were -inf anyway);
    # ~50 of the 193 columns
    n_all = max(int(nv.max()), 1)
    a_, b_, valid = a_[:, :n_all], b_[:, :n_all], valid[:, :n_all]
    # the valid segments are contiguous (the removed ones have no length), so the CDF at a_[0] and the b_'s suffices
    lm = _lm_bnd(mix, None, torch.cat([a_[:, :1], b_], 1))
    lm = torch.where(valid, lm, torch.full_like(lm, -float("inf")))
    if rw is not None and B > 0:
        model_, z_, rest_, M_ = rw[:4]
        mode_ = rw[4] if len(rw) > 4 else 1
        tau_ = rw[5] if len(rw) > 5 else 0.0
        M_ = min(int(M_), n_all)
        top = torch.topk(lm, M_, dim=1).indices                                # (B, M) - ties by index, both sides
        ta, tb = a_.gather(1, top), b_.gather(1, top)
        tv = valid.gather(1, top)
        tm = 0.5 * (ta + tb)
        vpc = vox_at(tm, o_f, d_f, posq)                                       # (B, M, 3)
        pos = o_f[:, None, :] + tm[..., None] * d_f[:, None, :]
        frac = ((pos * 1000.0 + OFF_MM) / posq - vpc).clamp(-1, 1)
        smid = tm.clamp_min(0.5)
        lf = torch.cat([frac, rest_[:, None, :3].expand(B, M_, 3), (torch.log(smid) / 4.0)[..., None],
                        rest_[:, None, 3:].expand(B, M_, rest_.shape[1] - 3)], 2).reshape(B * M_, -1)
        lz = canon_logz(model_, z_[:, None, :].expand(B, M_, z_.shape[1]).reshape(B * M_, -1), lf,
                        o_f[:, None, :].expand(B, M_, 3).reshape(-1, 3), d_f[:, None, :].expand(B, M_, 3).reshape(-1, 3),
                        vpc.reshape(-1, 3), posq, mode_, tau_).reshape(B, M_)
        lz = torch.where(tv, lz, torch.zeros_like(lz))
        lm = lm.scatter_add(1, top, lz.to(lm.dtype))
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
        ha = model.anchor_raw(z, ctx, t)                   # (+ the pointer term of HB-160, 2026-12-15)
        okA = ctx["ok"][t] if model.n_hyp == 0 else torch.cat([ctx["ok"][t], ctx["ok_hyp"][t]], 1)
        lsA = ctx["ls_nb"][t] if model.n_hyp == 0 else torch.cat([ctx["ls_nb"][t], ctx["ls_hyp"][t]], 1)
        a_logit = ha[:, :S].masked_fill(~okA, float("-inf"))
        a_mu = model.anchor_mu(ha, lsA, ctx["lrhat"][t])
        logit = torch.cat([logit, a_logit], 1)
        mu = torch.cat([mu, a_mu], 1)
        log_s = torch.cat([log_s, ha[:, 2 * S:]], 1)
    log_s = log_s.clamp(-14.0, 3.0)
    return (F.log_softmax(logit, 1), mu, torch.exp(log_s)), z


class LatState:
    """Adaptive statistics of the lateral escape, shared by encoder and decoder (integer counts; 2026-12-10). The model's
    15 classes cover -7..7; the escape used to get only the CDF floor (~16 bits) and the magnitude 4 bits per hex digit
    + 4, which put the real lateral cost 0.2-2.7% above the estimate on the test frames (EXP-0167)."""

    def __init__(self, edge: bool = False, canon: bool = False, canon_tau: float = 0.0):
        self.esc = np.array([[1, 64]] * 3, dtype=np.int64)        # per axis [escapes, symbols] (prior ~1.6%)
        # HB-221 (2026-12-23): renormalise the lateral classes over the canonical codes (see code_lateral); needs edge
        self.canon = int(canon)          # 1: the centre's projection (HB-145); 2: the ray's own voxel first (dv = 0)
        self.canon_tau = float(canon_tau)  # mode 2: the ray name only for chords >= tau x posQ (2026-12-24)
        assert not self.canon or edge, "lat_canon needs lat_edge"
        self.canon_miss = 0                                        # encoder: true codes the mask calls non-canonical
        self.mag = np.ones((3, 16), dtype=np.int64)                # per axis, min(|v| - 8, 15)
        # HB-176 (2026-12-18): "edge" mode - the model's 15 classes as trained (corrections clamped to +-7: an edge class
        # means |v| >= 7 that way), then at an edge a flag "beyond 7" with an adaptive probability per axis, then the
        # magnitude; the sign comes from the edge. The escape then follows the model's context instead of one rate
        self.edge = bool(edge)
        self.bey = np.array([[1, 2]] * 3, dtype=np.int64)          # per axis [beyond, edge symbols]

    def p_beyond(self, a: int) -> float:
        e, n = self.bey[a]
        return float(min(max(e / n, 1.0 / 4096), 1.0 - 1.0 / 4096))

    def update_beyond(self, a: int, n_bey: int, n_edge: int):
        self.bey[a, 0] += n_bey
        self.bey[a, 1] += n_edge
        if self.bey[a, 1] > 65536:
            self.bey[a] = np.maximum(self.bey[a] // 2, 1)

    def p_esc(self, a: int) -> float:
        e, n = self.esc[a]
        return float(min(max(e / n, 1.0 / 4096), 0.25))

    def update_esc(self, a: int, n_esc: int, n_all: int):
        self.esc[a, 0] += n_esc
        self.esc[a, 1] += n_all
        if self.esc[a, 1] > 65536:
            self.esc[a] = np.maximum(self.esc[a] // 2, 1)


RAY_EPS = 1e-9          # HB-221 mode 2: the ray crosses a voxel when its segment there is longer than this (m)


def on_ray(v: torch.Tensor, o: torch.Tensor, d: torch.Tensor, posq: float) -> torch.Tensor:
    """(B, J) bool: does the ray (o, d) cross voxel v (B, J, 3) inside the coded depth range [S0, S1)?"""
    tin, tout = seg_of(v, o, d, posq)
    return (tout - tin > RAY_EPS) & (tout > S0) & (tin < S1)


def ray_named(v: torch.Tensor, o: torch.Tensor, d: torch.Tensor, posq: float, tau: float = 0.0) -> torch.Tensor:
    """HB-221 (2026-12-24): (B, J) bool - is voxel v (B, J, 3) named by its own segment with lateral 0? The ray crosses
    it (on_ray) and, with tau > 0, its chord through the voxel is at least tau x posQ (a ray that only clips a corner
    leaves a short, unlikely segment: such voxels keep the centre's name)."""
    tin, tout = seg_of(v, o, d, posq)
    ok = (tout - tin > RAY_EPS) & (tout > S0) & (tin < S1)
    if tau > 0:
        ok = ok & (tout - tin >= tau * posq / 1000.0)
    return ok


def canon_mask(o: torch.Tensor, d: torch.Tensor, vp: torch.Tensor, posq: float, mode: int = 1,
               tau: float = 0.0) -> torch.Tensor:
    """HB-221 (2026-12-23): (B, 3, 3, 3) bool - is (ray voxel vp, lateral dv) for dv in {-1, 0, 1}^3 (axis order x, y, z
    = the lateral axes) the canonical code of its voxel v = vp + dv? Mode 1 (HB-145, split: center, as build_context):
    the ray voxel at the projection of v's centre on the ray. Mode 2 (ray first): a voxel the ray crosses is named by
    its own segment with dv = 0; the others by the centre's projection. Encoder and decoder compute it from the decoded
    ray voxel, so it decodes. tau (mode 2, 2026-12-24): only voxels whose chord is >= tau x posQ take the ray name
    (ray_named); the others keep the centre's."""
    ks = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    dv = torch.stack(torch.meshgrid(ks, ks, ks, indexing="ij"), -1).reshape(27, 3)
    o, d, vp = o.double(), d.double(), vp.double()
    v = vp[:, None, :] + dv[None]                                                  # (B, 27, 3)
    cen = (v * posq - OFF_MM) / 1000.0
    s = ((cen - o[:, None, :]) * d[:, None, :]).sum(-1)                            # (B, 27)
    r = torch.round(((o[:, None, :] + s[..., None] * d[:, None, :]) * 1000.0 + OFF_MM) / posq)
    ok = (r == vp[:, None, :]).all(-1)
    if mode == 2:
        zero = (dv == 0).all(1)[None].expand_as(ok)
        rn = ray_named(v, o, d, posq, tau)
        ok = torch.where(zero, rn | ok, ok & ~rn)
    return ok.reshape(-1, 3, 3, 3)


def canon_logz(model, z: torch.Tensor, lat_f: torch.Tensor, o: torch.Tensor, d: torch.Tensor, vp: torch.Tensor,
               posq: float, mode: int = 1, tau: float = 0.0) -> torch.Tensor:
    """HB-221 range stage (2026-12-23): log of the lateral mass on canonical codes, Z = 1 - sum over the non-canonical
    dv in {-1, 0, 1}^3 of p(dv | segment), for N candidate (row, segment) pairs given as their z, lateral features, ray
    and ray voxel vp. Encoder and decoder evaluate the same candidates."""
    N = z.shape[0]
    hz = model.lat_trunk(torch.cat([z, lat_f.float()], 1))
    nb = [6, 7, 8]
    oh = lambda c: F.one_hot(torch.full((N,), c, dtype=torch.int64), 15).to(hz.dtype)   # noqa: E731
    p0 = torch.exp(F.log_softmax(model.lat_heads[0](hz).double(), 1))[:, 6:9]          # (N, 3)
    p1n = torch.stack([torch.exp(F.log_softmax(model.lat_heads[1](torch.cat([hz, oh(c0)], 1)).double(), 1))[:, 6:9]
                       for c0 in nb], 1)                                                 # (N, 3, 3)
    p2n = torch.stack([torch.stack([torch.exp(F.log_softmax(model.lat_heads[2](
        torch.cat([hz, oh(c0), oh(c1)], 1)).double(), 1))[:, 6:9] for c1 in nb], 1) for c0 in nb], 1)  # (N, 3, 3, 3)
    nc = (~canon_mask(o, d, vp, posq, mode, tau)).double()
    w = (p0[:, :, None, None] * p1n[:, :, :, None] * p2n * nc).sum((1, 2, 3))
    return torch.log((1.0 - w).clamp_min(1e-6))


def code_lateral(cd, model, z, lat_f, dvox_true: torch.Tensor | None, st_lat: LatState | None = None,
                 canon: tuple | None = None) -> torch.Tensor:
    """Lateral correction (B, 3) int64, axes in turn; symbol 15 = escape (|value| > 7) then sign and magnitude. With
    st_lat (the real codec since 2026-12-10) the escape has an adaptive probability (the model's 15 classes are scaled by
    1 - p_esc) and the magnitude an adaptive 16-ary distribution (min(|v| - 8, 15), then the rest in hex digits)."""
    B = z.shape[0]
    hz = model.lat_trunk(torch.cat([z, lat_f.float()], 1))
    cls_list, out = [], torch.zeros(B, 3, dtype=torch.int64)
    cn = None
    if canon is not None and st_lat is not None and st_lat.canon and B > 0:
        # HB-221: q(c0, c1, c2) = p(c0, c1, c2) x [the code is canonical] for the 27 codes with |dv| <= 1 (the rest
        # unchanged), coded axis by axis with its marginals: the heads of axes 1 / 2 for the 3 / 9 prefixes in -1..1
        cm = canon_mask(*canon, mode=st_lat.canon, tau=st_lat.canon_tau)           # (B, 3, 3, 3)
        nb = [6, 7, 8]
        oh = lambda c: F.one_hot(torch.full((B,), c, dtype=torch.int64), 15).to(hz.dtype)   # noqa: E731
        p1n = torch.stack([torch.exp(F.log_softmax(model.lat_heads[1](torch.cat([hz, oh(c0)], 1)).double(), 1))
                           for c0 in nb], 1)                                       # (B, 3, 15)
        p2n = torch.stack([torch.stack([torch.exp(F.log_softmax(model.lat_heads[2](
            torch.cat([hz, oh(c0), oh(c1)], 1)).double(), 1)) for c1 in nb], 1) for c0 in nb], 1)   # (B, 3, 3, 15)
        nc = (~cm).double()
        m1 = (p2n[..., 6:9] * nc).sum(-1)                                          # (B, 3, 3) non-canonical c2 mass
        m0 = (p1n[..., 6:9] * m1).sum(-1)                                          # (B, 3)
        cn = (cm, p1n, p2n, m0, m1)
        if dvox_true is not None:
            dt = dvox_true
            inn = (dt.abs() <= 1).all(1)
            if inn.any():
                ii = (dt[inn] + 1).to(torch.int64)
                ok = cm[inn.nonzero().flatten(), ii[:, 0], ii[:, 1], ii[:, 2]]
                st_lat.canon_miss += int((~ok).sum())
    for a_ in range(3):
        inp = torch.cat([hz] + [F.one_hot(c, 15).to(hz.dtype) for c in cls_list], 1)
        pr = torch.exp(F.log_softmax(model.lat_heads[a_](inp).double(), 1))
        if cn is not None:
            cm, p1n, p2n, m0, m1 = cn
            pr = pr.clone()
            if a_ == 0:
                pr[:, 6:9] = pr[:, 6:9] * (1.0 - m0)
            elif a_ == 1:
                c0 = cls_list[0]
                i0 = ((c0 >= 6) & (c0 <= 8)).nonzero().flatten()
                if len(i0):
                    k0 = c0[i0] - 6
                    q = p1n[i0, k0].clone()
                    q[:, 6:9] = q[:, 6:9] * (1.0 - m1[i0, k0])
                    pr[i0] = q
            else:
                c0, c1 = cls_list
                i01 = ((c0 >= 6) & (c0 <= 8) & (c1 >= 6) & (c1 <= 8)).nonzero().flatten()
                if len(i01):
                    k0, k1 = c0[i01] - 6, c1[i01] - 6
                    q = p2n[i01, k0, k1].clone()
                    q[:, 6:9] = q[:, 6:9] * cm[i01, k0, k1].double()
                    pr[i01] = q
        if st_lat is not None and st_lat.edge:                     # HB-176: the clamped class, then beyond / magnitude
            ct = None if dvox_true is None else dvox_true[:, a_].clamp(-7, 7) + 7
            s = cd.code(cdf_from_probs(pr), ct, "lateral")
            val = s - 7
            ed = ((s == 0) | (s == 14)).nonzero().flatten()
            if len(ed):
                pb = st_lat.p_beyond(a_)
                ft = None if dvox_true is None else (dvox_true[ed, a_].abs() > 7).to(torch.int64)
                fl = cd.code(cdf_from_probs(torch.tensor([[1.0 - pb, pb]], dtype=torch.float64).expand(len(ed), -1)),
                             ft, "lateral")
                st_lat.update_beyond(a_, int(fl.sum()), len(ed))
                by = ed[fl == 1]
                if len(by):
                    vt = None if dvox_true is None else dvox_true[by, a_]
                    mt = None if vt is None else (vt.abs() - 8).clamp(max=15)
                    m = cd.code(cdf_from_counts(st_lat.mag[a_]).expand(len(by), -1), mt, "lateral")
                    big = (m == 15).nonzero().flatten()
                    mg = m.clone()
                    if len(big):
                        rest = code_uint(cd, None if vt is None else vt[big].abs() - 23, len(big), "lateral")
                        mg[big] = 15 + rest
                    cnt = np.bincount(m.numpy(), minlength=16)
                    st_lat.mag[a_] += 24 * cnt
                    if st_lat.mag[a_].sum() > 60000:
                        np.maximum(st_lat.mag[a_] // 2, 1, out=st_lat.mag[a_])
                    val[by] = torch.where(s[by] == 0, -(mg + 8), mg + 8)
            out[:, a_] = val
            cls_list.append(val.clamp(-7, 7) + 7)
            continue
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


def to_dev(v, dev):
    """A local-batch entry on the device: tensors, and the tuple of tensors of the placed previous scan (b["prev_pre"],
    moved once per frame in code_geometry; .to of a tensor already there is free). 2026-12-17: the GPU path failed on
    the tuple."""
    return tuple(x.to(dev) for x in v) if isinstance(v, tuple) else v.to(dev)


# ------------------------------------------------------------------------------------- the previous scan (inter)
def pose_side(T: np.ndarray) -> tuple[bytes, np.ndarray]:
    """The relative pose as side information (2026-12-15, the inter lattice HB-119): rotation vector and translation
    as 6 float32 (24 bytes), and the 4 x 4 transform both sides rebuild from them."""
    R = np.asarray(T, dtype=np.float64)[:3, :3]
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if ang < 1e-12:
        rv = np.zeros(3)
    else:
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        rv = w / (2.0 * math.sin(ang)) * ang
    v6 = np.concatenate([rv, np.asarray(T, dtype=np.float64)[:3, 3]]).astype(np.float32)
    return v6.tobytes(), pose_from_side(v6)


def pose_from_side(v6: np.ndarray) -> np.ndarray:
    v = np.asarray(v6, dtype=np.float32).astype(np.float64)
    rv, t = v[:3], v[3:]
    th = float(np.linalg.norm(rv))
    K_ = np.array([[0.0, -rv[2], rv[1]], [rv[2], 0.0, -rv[0]], [-rv[1], rv[0], 0.0]]) / (th if th > 0 else 1.0)
    R = np.eye(3) + math.sin(th) * K_ + (1.0 - math.cos(th)) * (K_ @ K_)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def prev_scan_state(st: "FrameState", prev_vox: np.ndarray | None, T: np.ndarray, dedup: bool = False):
    """The previous scan, decoded at this frame's posQ (voxels prev_vox), placed on this frame's lasers once per frame
    with this frame's side information - as build_context places it in training (prev_placement)."""
    pv = np.zeros((0, 3), dtype=np.int64) if prev_vox is None else np.asarray(prev_vox, dtype=np.int64)
    if dedup and len(pv):                    # ANA-0024: the reference state = the occupied voxels, lexicographic order
        pv = np.unique(pv, axis=0)
    K = st.K
    b = dict(pp=torch.from_numpy(st.cen(pv)), fid_pp=torch.zeros(len(pv), dtype=torch.int64),
             T=torch.from_numpy(np.asarray(T, dtype=np.float64))[None],
             mF=torch.from_numpy(st.m.astype(np.float64))[None],
             ca=torch.from_numpy(np.nan_to_num(st.a[:K]))[None], cc=torch.from_numpy(np.nan_to_num(st.c[:K]))[None],
             th0F=torch.from_numpy(st.th0[:K].astype(np.float64))[None])
    if st.unit is not None:                  # nuScenes (HB-154): the placed points' time from their azimuth
        b["nusc_time"] = True
    return prev_placement(b, st.posq, dedup=dedup)


# --------------------------------------------------------------------------------------------- the frame coder
class FrameState:
    """Per-laser arrays of one frame (side information in its float32 form)."""

    def __init__(self, posq, counts, th0_q, a_q, c_q, m, u_list, unit: float | None = None, lead: int | None = None,
                 side_scale: tuple[int, int] = (0, 0), h_off: float = 0.0):
        """th0_q / a_q / c_q: int16 codes (quant_side); both sides use their dequantised values. unit (nuScenes, ADR-0016,
        stream "LATN"): the azimuth per firing (float32 side information); u is then in firings and the time of every
        return comes from th0 and u (pcc.lattice.data_nuscenes.sweep_time). None: KITTI (0.09-deg units, file azimuth)."""
        self.posq = float(posq)
        self.K = len(counts)
        self.n = np.asarray(counts, dtype=np.int64)
        self.codes = (np.asarray(th0_q, dtype=np.int16), np.asarray(a_q, dtype=np.int16), np.asarray(c_q, dtype=np.int16))
        self.th0 = self.codes[0].astype(np.float64) * Q_TH0
        self.side_scale = (int(side_scale[0]), int(side_scale[1]))         # cone code steps x 2^k (side_scales)
        self.a = self.codes[1].astype(np.float64) * (Q_A * 2 ** self.side_scale[0])
        self.c = self.codes[2].astype(np.float64) * (Q_C * 2 ** self.side_scale[1])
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
        # flat storage (2026-12-11, the batched step updates): one array over all returns, laser by laser, and the
        # per-laser arrays as views into it (writes through either form are the same)
        self.off = np.concatenate([[0], np.cumsum(self.n)]).astype(np.int64)
        N = int(self.off[-1])
        self.vt_flat = np.zeros((N, 3), dtype=np.int64)
        self.vp_flat = np.zeros((N, 3), dtype=np.int64)
        self.thd_flat = np.zeros(N)
        self.fbb_flat = np.zeros(N, dtype=np.float32)                   # base model's bits per decoded point (HB-114)
        self.res_flat = np.zeros(N)                                     # own prediction error per decoded point (geo_surprise)
        self.done_flat = np.zeros(N, dtype=bool)                        # decoded flags (sector order, HB-151)
        self.pf_flat = np.zeros((N, 3))                                 # decoded positions (ray mode, HB-122)
        self.jl_flat = np.zeros((N, 2), dtype=np.int64)                 # decoded lateral steps (ray mode)
        sl = [slice(int(self.off[k]), int(self.off[k + 1])) for k in range(self.K)]
        self.vt = [self.vt_flat[s] for s in sl]
        self.vp = [self.vp_flat[s] for s in sl]
        self.thd = [self.thd_flat[s] for s in sl]
        self.fbb = [self.fbb_flat[s] for s in sl]
        self.done = [self.done_flat[s] for s in sl]
        self.nom_flat = np.concatenate(self.nom) if N else np.zeros(0)
        self.u_flat = np.concatenate(self.u).astype(np.int64) if N else np.zeros(0, dtype=np.int64)
        self.tt_flat = None if self.tt is None else (np.concatenate(self.tt) if N else np.zeros(0))
        self.dec = np.zeros(self.K, dtype=np.int64)
        self.sec = None
        self.grp = None                                                # laser bands (HB-164)
        self.stagger = 0.0                                             # brick-laid tiles (HB-179)
        self.cov_flat = None
        self.prev_pre = None                                           # the placed previous scan (inter, HB-119)
        self.tq = None                                                 # HB-210: the decoded pose's translation
        self.row_key = "nominal"                                       # where the rows-above windows sit (HB-170)
        self.dsorted: dict = {}                                        # (row, chain) -> [buffer, n]: sorted decoded azimuths
        self._vw = None                                                # VEC_WINDOWS: padded per-chain arrays (_vw_ready)
        self.head_off_flat = np.full(N, np.nan)                        # HB-175: the chain heads' sent azimuth offsets
        self.msg_flat = np.zeros((N, MSG_G))                           # HB-181: the decoded returns' messages
        # HB-192 (2026-12-19): the lasers' horizontal emitter offsets (a sensor constant of the model, kw h_off; no side
        # information): the units are firing azimuths, decoded azimuths are firing azimuths, rays start at the emitter
        self.h_off = float(h_off)
        self.h_flat = np.repeat(h_offsets(np.arange(self.K), self.h_off), self.n) if self.h_off else None
        # the links between lasers (rows-above windows) keep the observed azimuths (as build_context): their own array
        # with offsets, the same array without; and the decoded horizontal ranges for the targets' observed keys
        self.thd_obs_flat = np.zeros(N) if self.h_off else self.thd_flat
        self.thd_obs = [self.thd_obs_flat[s] for s in sl]
        self.rho_flat = np.zeros(N) if self.h_off else None

    def set_sectors(self, S: int, stagger: float = 0.0):
        """HB-151: each laser's returns cut into S azimuth sectors (from the nominal azimuth, as build_context), decoded
        as independent chains; the chain of (laser, sector) lists its returns in firing order. stagger (HB-179, degrees,
        after set_bands): band b's boundaries moved earlier by b * stagger, without wrap (up to S + 1 + (bands - 1) *
        stagger / sector chains per laser), and
        cov marks the returns whose nominal azimuth lies in the band above's chain with the same index (the codec waits
        for, and the context reads, that band's rows there - build_context(stagger=...))."""
        self.stagger = float(stagger) if (stagger and self.grp is not None) else 0.0
        rel = [np.mod(self.nom[k] - np.pi, 2 * np.pi) for k in range(self.K)]
        if self.stagger:
            sh = math.radians(self.stagger)
            self.sec = [np.floor(S * (rel[k] + self.grp[k] * sh) / (2 * np.pi)).astype(np.int64) for k in range(self.K)]
            Lp = 2 * np.pi / S
            self.cov = []
            for k in range(self.K):
                g_, s_ = self.grp[k], self.sec[k].astype(np.float64)
                gap = np.maximum(s_ * Lp - (g_ - 1) * sh, 0.0) - np.maximum(s_ * Lp - g_ * sh, 0.0)
                self.cov.append((g_ > 0) & (np.floor(S * (rel[k] + (g_ - 1) * sh) / (2 * np.pi)).astype(np.int64)
                                            == self.sec[k]) & (gap >= sh - 1e-9))
            self.cov_flat = np.concatenate(self.cov) if self.cov else np.zeros(0, dtype=bool)
            S = max([S] + [int(x.max()) + 1 for x in self.sec if len(x)])     # the shifted indices (both sides agree)
        else:
            self.sec = [np.clip(np.floor(S * rel[k] / (2 * np.pi)).astype(np.int64), 0, S - 1) for k in range(self.K)]
        self.S = int(S)
        self._vw = None
        self.chains = [[np.where(self.sec[k] == s_)[0] for s_ in range(S)] for k in range(self.K)]
        self.ptr = np.zeros((self.K, S), dtype=np.int64)
        self.sec_flat = np.concatenate(self.sec) if self.sec else np.zeros(0, dtype=np.int64)
        # vectorised scheduling (2026-12-11): the chains padded with the sentinel n_k, and per laser the cumulative
        # count of its returns in each sector (laser k's n_k + 1 rows start at off[k] + k)
        L = max([len(c) for ch in self.chains for c in ch] + [0])
        self.ch_pad = np.zeros((self.K, S, L + 1), dtype=np.int64)
        for k in range(self.K):
            for s_ in range(S):
                c = self.chains[k][s_]
                self.ch_pad[k, s_, :len(c)] = c
                self.ch_pad[k, s_, len(c):] = self.n[k]
        self.cs = np.zeros((int(self.n.sum()) + self.K, S), dtype=np.int64)
        for k in range(self.K):
            o_ = int(self.off[k]) + k
            if self.n[k]:
                self.cs[o_ + 1:o_ + 1 + int(self.n[k])] = np.cumsum(np.eye(S, dtype=np.int64)[self.sec[k]], 0)

    def set_bands(self, starts):
        """HB-164 (2026-12-14): the lasers cut into bands of consecutive lasers (band starts, e.g. (16, 32, 48)); a laser
        does not wait for (nor see, build_context(bands=...)) a row of another band, so the bands advance in parallel."""
        g = np.zeros(self.K, dtype=np.int64)
        for s_ in sorted(int(x) for x in starts):
            if 0 < s_ < self.K:
                g[s_:] += 1
        self.grp = g

    def cen(self, v: np.ndarray) -> np.ndarray:
        return (v.astype(np.float64) * self.posq - OFF_MM) / 1000.0

    def est_azimuth(self, k: int, i: int) -> float:
        ho = self.head_off_flat[int(self.off[k]) + i]
        if np.isfinite(ho):                                         # HB-175: a chain head with its sent offset
            return float(self.nom[k][i] + ho)
        if i == 0:
            return float(self.th0[k])
        if self.sec is not None and not self.done[k][i - 1]:       # a sector's first return: the nominal azimuth
            return float(self.nom[k][i])
        un = UNIT if self.unit is None else self.unit
        return float(self.thd[k][i - 1] + un * (self.u[k][i] - self.u[k][i - 1]))

    def row_window(self, k: int, i: int, o: int) -> tuple[int, int]:
        r = k - o
        if self.row_key == "decoded":                            # HB-170
            tsec = None if self.sec is None else np.array([int(self.sec[k][i])])
            ev = self.key_azimuth_vec(np.array([k]), np.array([i]), np.array([self.est_azimuth(k, i)]))
            c0 = int(self.dec_c0(r, ev, tsec)[0])
        else:
            ev = self.key_azimuth_vec(np.array([k]), np.array([i]), np.array([self.est_azimuth(k, i)]))
            c0 = int(np.searchsorted(self.nom[r], ev[0]))
        return max(0, c0 - WIN), min(int(self.n[r]), c0 + self.lead)

    def est_azimuth_vec(self, tk: np.ndarray, ti: np.ndarray) -> np.ndarray:
        """est_azimuth for many (laser, index) pairs at once (the same arithmetic per element)."""
        out = np.empty(len(tk))
        g = self.off[tk] + ti
        first = ti == 0
        out[first] = self.th0[tk[first]]
        rest = ~first
        if self.sec is not None:
            ss = rest.copy()
            ss[rest] = ~self.done_flat[g[rest] - 1]
            out[ss] = self.nom_flat[g[ss]]
            rest &= ~ss
        un = UNIT if self.unit is None else self.unit
        gr = g[rest]
        out[rest] = self.thd_flat[gr - 1] + un * (self.u_flat[gr] - self.u_flat[gr - 1])
        ho = self.head_off_flat[g]
        hh = np.isfinite(ho)                                         # HB-175: the chain heads with their sent offsets
        out[hh] = self.nom_flat[g[hh]] + ho[hh]
        return out

    def key_azimuth_vec(self, tk: np.ndarray, ti: np.ndarray, est: np.ndarray) -> np.ndarray:
        """HB-192: the targets' observed azimuths for the rows-above windows - the estimated firing azimuth + the
        emitter offset's shift at the horizontal range of the laser's previous return in the target's chain (10 m
        without one), as build_context's th_key. Without offsets: est."""
        if self.h_flat is None:
            return est
        g = self.off[tk] + ti
        prev = ti > 0
        if self.sec is not None:
            prev[prev] = self.sec_flat[g[prev] - 1] == self.sec_flat[g[prev]]
        rho = np.full(len(tk), 10.0)
        rho[prev] = self.rho_flat[g[prev] - 1]
        rho = np.maximum(rho, 0.5)
        h = self.h_flat[g]
        return est + np.arctan2(h, np.sqrt(np.maximum(rho * rho - h * h, 1e-6)))

    def note_decoded(self, g: np.ndarray):
        """HB-170: keep, per (row, sector chain), the sorted decoded azimuths of its decoded returns (flat indices g just
        decoded, their thd set) - so dec_c0 counts the returns below an azimuth with two binary searches instead of a
        sort of the whole row per call (2026-12-18: the sort cost ~20% of the encode time on a CPU crop). A buffer per
        chain sized to the chain; the azimuths arrive almost in order, so an insertion is usually an append."""
        if self.row_key != "decoded":
            return
        lz = np.searchsorted(self.off, g, side="right") - 1                        # the laser of each flat index
        sz = self.sec_flat[g] if self.sec is not None else np.zeros(len(g), dtype=np.int64)
        vw = self._vw_ready() if VEC_WINDOWS != "0" else None
        for gi, r, s_ in zip(g.tolist(), lz.tolist(), sz.tolist()):
            key = (r, s_)
            buf = self.dsorted.get(key)
            if buf is None:
                cap = len(self.chains[r][s_]) if self.sec is not None else int(self.n[r])
                if vw is not None:                                 # a view of the padded row (+inf beyond n)
                    buf = self.dsorted[key] = [vw["D"][r * vw["S"] + s_, :cap], 0]
                else:
                    buf = self.dsorted[key] = [np.empty(cap), 0]
            a, n_ = buf
            v = self.thd_obs_flat[gi]
            if n_ == 0 or v >= a[n_ - 1]:
                a[n_] = v
            else:
                pos = int(np.searchsorted(a[:n_], v))
                a[pos + 1:n_ + 1] = a[pos:n_].copy()
                a[pos] = v
            buf[1] = n_ + 1
            if vw is not None:
                vw["nd"][r * vw["S"] + s_] = n_ + 1

    def _dsorted(self, key) -> np.ndarray | None:
        buf = self.dsorted.get(key)
        return None if buf is None else buf[0][:buf[1]]

    def _vw_ready(self) -> dict:
        """VEC_WINDOWS (2026-12-22): per (laser, sector chain) - one chain per laser without sectors - the chain's
        nominal azimuths and its sorted decoded azimuths in padded rows (+inf beyond the valid entries); the dsorted
        buffers become views of the decoded rows (ones made before are copied in). The whole rows' nominal azimuths for
        row_key "nominal". ok: every chain's and row's nominal azimuths are sorted (else the loop is used, as its
        searchsorted on an unsorted array is not reproduced)."""
        if self._vw is not None:
            return self._vw
        S = self.S if self.sec is not None else 1
        chs = [[self.chains[k][s_] for s_ in range(S)] if self.sec is not None else [np.arange(int(self.n[k]))]
               for k in range(self.K)]
        L = max([len(c) for ch in chs for c in ch] + [1])
        C = self.K * S
        nom = np.full((C, L), np.inf)
        ln = np.zeros(C, dtype=np.int64)
        ok = True
        for k in range(self.K):
            for s_ in range(S):
                c = chs[k][s_]
                j = k * S + s_
                ln[j] = len(c)
                if len(c):
                    v = self.nom[k][c]
                    nom[j, :len(c)] = v
                    ok = ok and bool(np.all(v[1:] >= v[:-1]))
        nmax = max(int(self.n.max()) if self.K else 1, 1)
        rown = np.full((self.K, nmax), np.inf)
        for k in range(self.K):
            v = self.nom[k]
            rown[k, :len(v)] = v
            ok = ok and bool(np.all(v[1:] >= v[:-1]))
        D = np.full((C, L), np.inf)
        nd = np.zeros(C, dtype=np.int64)
        for (r, s_), buf in self.dsorted.items():
            j = r * S + s_
            a_, n_ = buf
            D[j, :n_] = a_[:n_]
            nd[j] = n_
            buf[0] = D[j, :len(a_)]
        self._vw = dict(S=S, nom=nom, len=ln, rownom=rown, rowlen=self.n.astype(np.int64), D=D, nd=nd, ok=ok)
        return self._vw

    def dec_c0_vec(self, rr: np.ndarray, ev: np.ndarray, tsec: np.ndarray | None) -> np.ndarray:
        """dec_c0 for targets in many rows at once (rr per target): the same counts by bsearch_rows on the padded
        arrays - the decoded azimuths below ev, and the undecoded suffix's nominal azimuths below ev - corr (a sorted
        chain's suffix count is max(0, count in the chain - decoded))."""
        vw = self._vw_ready()
        S = vw["S"]
        if self.sec is None:
            j = rr
            p = self.dec[rr]
            last = p - 1
        else:
            j = rr * S + tsec
            p = self.ptr[rr, tsec]
            last = self.ch_pad[rr, tsec, np.maximum(p - 1, 0)]
        g = self.off[rr] + np.maximum(last, 0)
        corr = np.where(p > 0, self.thd_obs_flat[g] - self.nom_flat[g], 0.0)
        nd = bsearch_rows(vw["D"], j, ev, vw["nd"])
        ns = bsearch_rows(vw["nom"], j, ev - corr, vw["len"])
        rank = nd + np.maximum(ns - p, 0)
        if self.sec is None:
            return rank
        Lc = vw["len"][j]
        top = np.maximum(Lc - 1, 0)
        out = np.where(rank < Lc, self.ch_pad[rr, tsec, np.minimum(rank, top)], self.ch_pad[rr, tsec, top] + 1)
        out[Lc == 0] = 0
        return out

    def dec_c0(self, rr: int, ev: np.ndarray, tsec: np.ndarray | None) -> np.ndarray:
        """HB-170: the window's index in row rr for targets at estimated azimuths ev - the number of the row's returns
        (of the target's sector chain, with sectors) below ev: the decoded ones by their decoded azimuths (sorted,
        note_decoded), the undecoded rest of the chain (a suffix: chains decode in order) by their nominal azimuths
        shifted by the chain's last decoded deviation (monotone). When a target is ready, the returns around its window
        are decoded, so the count is the rank build_context(row_key="decoded") gives on the local array. With sectors
        the rank within the chain is mapped back to the laser's index."""
        nom, thd = self.nom[rr], self.thd_obs[rr]
        if self.sec is None:
            p = int(self.dec[rr])
            corr = float(thd[p - 1] - nom[p - 1]) if p > 0 else 0.0
            D = self._dsorted((rr, 0))
            nd = np.searchsorted(D, ev) if D is not None else np.zeros(len(ev), dtype=np.int64)
            return nd + np.searchsorted(nom[p:], ev - corr)
        out = np.zeros(len(ev), dtype=np.int64)
        for s_ in np.unique(tsec):
            m_ = tsec == s_
            ch = self.chains[rr][s_]
            if not len(ch):
                out[m_] = 0
                continue
            p = int(self.ptr[rr, s_])
            corr = float(thd[ch[p - 1]] - nom[ch[p - 1]]) if p > 0 else 0.0
            D = self._dsorted((rr, int(s_)))
            nd = np.searchsorted(D, ev[m_]) if D is not None else np.zeros(int(m_.sum()), dtype=np.int64)
            rank = nd + np.searchsorted(nom[ch[p:]], ev[m_] - corr)
            out[m_] = np.where(rank < len(ch), ch[np.minimum(rank, len(ch) - 1)], ch[-1] + 1)
        return out

    def windows(self, tk: np.ndarray, est: np.ndarray, o: int, ti: np.ndarray | None = None):
        """row_window of laser k - o for every target: (valid, r, lo, hi); valid = the row exists and is not empty.
        ti (the targets' indices) is needed with row_key "decoded" and sectors (the target's sector)."""
        r = tk - o
        valid = r >= 0
        valid[valid] = self.n[r[valid]] > 0
        if self.grp is not None:                                 # HB-164: a row of another band is not waited for
            same = self.grp[r[valid]] == self.grp[tk[valid]]
            if self.stagger:                                     # HB-179: the band above where the target is covered
                assert ti is not None, "windows: stagger needs the targets' indices"
                same |= (self.grp[r[valid]] == self.grp[tk[valid]] - 1) & self.cov_flat[self.off[tk[valid]] + ti[valid]]
            valid[valid] = same
        lo = np.zeros(len(tk), dtype=np.int64)
        hi = np.zeros(len(tk), dtype=np.int64)
        rv = r[valid]
        c0 = np.zeros(len(rv), dtype=np.int64)
        if self.h_flat is not None:                              # HB-192: the observed key
            assert ti is not None, "windows: h_off needs the targets' indices"
            est = self.key_azimuth_vec(tk, ti, est)
        ev = est[valid]
        tsec = None
        if self.row_key == "decoded" and self.sec is not None:
            assert ti is not None, "windows: row_key decoded with sectors needs the targets' indices"
            tsec = self.sec_flat[self.off[tk[valid]] + ti[valid]]
        vec = VEC_WINDOWS != "0" and self._vw_ready()["ok"]
        if vec:
            vw = self._vw
            if self.row_key == "decoded":
                c0 = self.dec_c0_vec(rv, ev, tsec)
            else:
                c0 = bsearch_rows(vw["rownom"], rv, ev, vw["rowlen"])
        if not vec or VEC_WINDOWS == "check":
            c0v, c0 = c0, np.zeros(len(rv), dtype=np.int64)
            for rr in np.unique(rv):
                sel = rv == rr
                if self.row_key == "decoded":
                    c0[sel] = self.dec_c0(int(rr), ev[sel], None if tsec is None else tsec[sel])
                else:
                    c0[sel] = np.searchsorted(self.nom[rr], ev[sel])
            if vec:
                assert np.array_equal(c0v, c0), "VEC_WINDOWS check: the vectorised window index differs"
        lo[valid] = np.maximum(0, c0 - WIN)
        hi[valid] = np.minimum(self.n[rv], c0 + self.lead)
        return valid, np.where(valid, r, 0), lo, hi

    def ready_targets(self, rows: list[int]) -> list[tuple[int, int]]:
        """The step's targets, as [(k, i) for k if ready(k)] or [(k, ready_sector(k, s)) for k, s if >= 0] in (k, s)
        order - vectorised (2026-12-11)."""
        if self.sec is None:
            tk = np.nonzero(self.dec < self.n)[0]
            ti = self.dec[tk]
            ok = np.ones(len(tk), dtype=bool)
            est = self.est_azimuth_vec(tk, ti)
            for o in rows:
                valid, r, lo, hi = self.windows(tk, est, o, ti)
                ok &= ~valid | (self.dec[r] >= hi)
            return list(zip(tk[ok].tolist(), ti[ok].tolist()))
        K, S = self.ptr.shape
        cand = np.take_along_axis(self.ch_pad, self.ptr[..., None], 2)[..., 0]            # (K, S)
        kk, ss = np.nonzero(cand < self.n[:, None])
        ti = cand[kk, ss]
        ok = np.ones(len(kk), dtype=bool)
        est = self.est_azimuth_vec(kk, ti)
        for o in rows:
            valid, r, lo, hi = self.windows(kk, est, o, ti)
            fu = cand[r, ss]                                     # row r's first undecoded return of sector s
            a = np.maximum(lo, fu)
            base = self.off[r] + r
            cnt = np.where(hi > a, self.cs[base + np.maximum(hi, a), ss] - self.cs[base + a, ss], 0)
            ok &= ~valid | (cnt == 0)
        return list(zip(kk[ok].tolist(), ti[ok].tolist()))

    def ready(self, k: int, rows: list[int]) -> bool:
        i = int(self.dec[k])
        if i >= self.n[k]:
            return False
        for o in rows:
            assert not self.stagger, "ready: stagger (HB-179) with ready_targets only"
            if k - o < 0 or self.n[k - o] == 0 or (self.grp is not None and self.grp[k - o] != self.grp[k]):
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
        assert not self.stagger, "ready_sector: stagger (HB-179) with ready_targets only"
        for o in rows:
            r = k - o
            if r < 0 or self.n[r] == 0 or (self.grp is not None and self.grp[r] != self.grp[k]):
                continue
            lo, hi = self.row_window(k, i, o)
            if hi > lo:
                same = self.sec[r][lo:hi] == s
                if not self.done[r][lo:hi][same].all():
                    return -1
        return i

    def set_thd(self, k: int, i: int):
        """Decoded azimuth of point i on its laser's branch (as build_context: nominal + wrapped difference)."""
        self.set_thd_flat(np.array([self.off[k] + i], dtype=np.int64))

    def set_thd_flat(self, g: np.ndarray):
        """set_thd for the returns of flat indices g at once (one call per wavefront step, 2026-12-11; the same
        arithmetic on both sides - the batch is the step's targets in both)."""
        tt = None if self.tt_flat is None else torch.from_numpy(self.tt_flat[g])
        m = torch.from_numpy(np.broadcast_to(self.m, (len(g), 6)).copy())
        q = undo_motion(m, torch.from_numpy(self.cen(self.vt_flat[g])), tt=tt)
        nom = torch.from_numpy(self.nom_flat[g])
        th = torch.atan2(q[:, 1], q[:, 0])
        if self.h_flat is not None:                    # HB-192: the firing azimuth (as build_context); observed kept
            self.thd_obs_flat[g] = (nom + wrap_pi(th - nom)).numpy()
            rho2 = q[:, 0] ** 2 + q[:, 1] ** 2
            self.rho_flat[g] = torch.sqrt(rho2).numpy()
            h = torch.from_numpy(self.h_flat[g])
            th = th - torch.atan2(h, torch.sqrt((rho2 - h * h).clamp_min(1e-6)))
        self.thd_flat[g] = (nom + wrap_pi(th - nom)).numpy()

    def dprev_flat(self, g: np.ndarray, i: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """The previous return's lateral correction (vt - vp, clipped to +-1) and its flag, for flat indices g with
        in-laser indices i (zeros where i = 0; read as stored - the schedule is the same on both sides). With sectors
        (2026-12-11) the flag is 0 where the previous return is in another sector, as build_context's lat_f in training
        (it was 1 there before: 8 returns per laser)."""
        has = i > 0
        if self.sec is not None:
            has[has] = self.sec_flat[g[has] - 1] == self.sec_flat[g[has]]
        d = np.zeros((len(g), 3), dtype=np.int64)
        d[has] = (self.vt_flat[g[has] - 1] - self.vp_flat[g[has] - 1]).clip(-1, 1)
        return torch.from_numpy(d.astype(np.float64)), torch.from_numpy(has.astype(np.float64))


def local_batch(st: FrameState, targets: list[tuple[int, int]], rows: list[int], hist: int = HIST,
                target_decoded: bool = False, with_ids: bool = False):
    """Concatenated local arrays (one fid per target) and the row of each target. hist: previous returns of the laser
    (72 for models with the physical hypotheses: the self-similar copy looks 64 firings back). target_decoded: the target
    enters as its decoded voxel centre (for the base model's bits after decoding, HB-114). with_ids: also the (laser,
    index) of every local row. Per target, in order: the windows of the rows above (farthest first), the laser's
    previous returns, the target (vectorised 2026-12-11; the same arrays as the loop it replaced)."""
    tk = np.array([k for k, _ in targets], dtype=np.int64)
    ti = np.array([i for _, i in targets], dtype=np.int64)
    T = len(targets)
    est = st.est_azimuth_vec(tk, ti)
    R, LO, HI = [], [], []
    for o in sorted(rows, reverse=True):
        valid, r, lo, hi = st.windows(tk, est, o, ti)
        R.append(r)
        LO.append(lo)
        HI.append(np.where(valid, hi, lo))
    R += [tk, tk]
    LO += [np.maximum(0, ti - hist), ti]
    HI += [ti, ti + 1]
    R, LO, HI = np.stack(R, 1), np.stack(LO, 1), np.stack(HI, 1)            # (T, parts)
    P = R.shape[1]
    Ln = np.maximum(HI - LO, 0).reshape(-1)
    part = np.repeat(np.arange(T * P), Ln)
    within = np.arange(int(Ln.sum())) - np.repeat(np.cumsum(Ln) - Ln, Ln)
    lr = R.reshape(-1)[part]                                                # laser of every local row
    li = LO.reshape(-1)[part] + within                                      # its index in the laser
    g = st.off[lr] + li
    fid = part // P
    pts = st.cen(st.vt_flat[g])
    if not target_decoded:
        pts[part % P == P - 1] = 0.0
    M = len(g)
    b = dict(p=torch.from_numpy(pts), laser=torch.from_numpy(lr.astype(np.int64)),
             u=torch.from_numpy(st.u_flat[g].astype(np.float64)), th0=torch.from_numpy(st.th0[lr]),
             a=torch.from_numpy(st.a[lr]), c=torch.from_numpy(st.c[lr]), fid=torch.from_numpy(fid.astype(np.int64)),
             m=torch.from_numpy(np.broadcast_to(st.m, (M, 6)).copy()),
             geo_res=torch.from_numpy(st.res_flat[g]),           # read only by geo_surprise models (2026-12-15)
             head_off=torch.from_numpy(st.head_off_flat[g]))     # read only by head_offsets models (HB-175)
    if st.h_flat is not None:                                # HB-192: the emitter offsets of the rows' lasers
        b["h"] = torch.from_numpy(st.h_flat[g])
    if st.prev_pre is not None:                              # inter: the previous scan, placed once per frame
        b["prev_pre"] = st.prev_pre
    if st.tq is not None:                                    # HB-210: read only by temporal_motion models
        b["tq"] = torch.from_numpy(st.tq)
    if st.unit is not None:                                  # nuScenes: firing units and side-information times
        b["unit"] = torch.full((M,), st.unit, dtype=torch.float64)
        b["tt"] = torch.from_numpy(st.tt_flat[g])
    tpos = torch.from_numpy(np.cumsum(np.bincount(fid, minlength=T)) - 1)
    if with_ids:
        return b, tpos, (lr, li)
    return b, tpos


# ------------------------------------------------------------------------------- the chain heads' offsets (HB-175)
def head_index(st: "FrameState", S: int) -> list[tuple[int, int, int, int]]:
    """The chain heads (laser k, index i, sector s, occurrence of s along the laser) in coding order: laser by laser,
    along each laser in firing order. A head is a return with no earlier return of its laser in its sector chain: the
    first return, and with S > 1 sectors (from the nominal azimuth, as set_sectors / build_context) every change of
    sector - build_context's fallback to the nominal azimuth (no decoded earlier return in the tile)."""
    out = []
    for k in range(st.K):
        n = int(st.n[k])
        if n == 0:
            continue
        if S > 1:
            assert not st.stagger, "head_index (HB-175): not with stagger (HB-179)"
            sk = np.clip(np.floor(S * np.mod(st.nom[k] - np.pi, 2 * np.pi) / (2 * np.pi)).astype(np.int64), 0, S - 1)
            idx = np.where(np.r_[True, sk[1:] != sk[:-1]])[0]
        else:
            sk = np.zeros(n, dtype=np.int64)
            idx = np.array([0])
        occ: dict = {}
        for i in idx.tolist():
            s_ = int(sk[i])
            out.append((k, i, s_, occ.get(s_, 0)))
            occ[s_] = occ.get(s_, 0) + 1
    return out


def head_true_offsets(st: "FrameState", heads, p_true: list[np.ndarray]) -> np.ndarray:
    """Encoder: each head's true azimuth (motion undone, as the decoded azimuths) minus its nominal azimuth (rad)."""
    if not heads:
        return np.zeros(0)
    k_ = np.array([h[0] for h in heads])
    i_ = np.array([h[1] for h in heads])
    g = st.off[k_] + i_
    pt = torch.from_numpy(np.stack([p_true[k][i] for k, i, _, _ in heads]))
    m = torch.from_numpy(np.broadcast_to(st.m, (len(heads), 6)).copy())
    tt = None if st.tt_flat is None else torch.from_numpy(st.tt_flat[g])
    q = undo_motion(m, pt, tt=tt)
    nom = torch.from_numpy(st.nom_flat[g])
    th = torch.atan2(q[:, 1], q[:, 0])
    if st.h_flat is not None:                                  # HB-192: the firing azimuth
        h = torch.from_numpy(st.h_flat[g])
        th = th - torch.atan2(h, torch.sqrt((q[:, 0] ** 2 + q[:, 1] ** 2 - h * h).clamp_min(1e-6)))
    return wrap_pi(th - nom).numpy()


def code_head_offsets(cd, st: "FrameState", heads, kv: np.ndarray | None) -> np.ndarray:
    """HB-175: the heads' quantised offsets (integers in units of posQ / r_ref), each as the residual against the same
    laser's previous head + the laser above's increment between the same two chains (decodable: the laser above comes
    first; 41 dev frames: 14.0 -> 5.3 mrad rms), as an adaptive bit-length symbol (0: residual 0), the sign and the low
    bits uniform. kv: the encoder's values in head order; returns the values (the decoder's)."""
    n = len(heads)
    out = np.zeros(n, dtype=np.int64)
    pos = {(k, s_, o_): j for j, (k, _, s_, o_) in enumerate(heads)}
    cnt = np.ones(16, dtype=np.int64)
    HALF = cdf_from_probs(torch.full((1, 2), 0.5, dtype=torch.float64))
    last: dict = {}                                                # laser -> its previous head's position
    for j, (k, i, s_, o_) in enumerate(heads):
        pred = 0
        jp = last.get(k)
        if jp is not None:
            pred = int(out[jp])
            _, _, sp, op = heads[jp]
            a1, a0 = pos.get((k - 1, s_, o_)), pos.get((k - 1, sp, op))
            if a1 is not None and a0 is not None and a1 < j and a0 < j:
                pred += int(out[a1] - out[a0])
        r = None if kv is None else int(kv[j]) - pred
        ar = None if r is None else abs(r)
        bl = None if r is None else min(int(ar).bit_length(), 15)
        bl = int(cd.code(cdf_from_counts(cnt), None if bl is None else torch.tensor([bl]), "head")[0])
        cnt[bl] += 24
        if cnt.sum() > 60000:
            np.maximum(cnt // 2, 1, out=cnt)
        val = 0
        if bl > 0:
            sg = int(cd.code(HALF, None if r is None else torch.tensor([int(r < 0)]), "head")[0])
            if bl == 15:                                            # very large: the magnitude raw
                mg = int(code_uint(cd, None if ar is None else torch.tensor([ar]), 1, "head")[0])
            else:
                low = None if ar is None else ar - (1 << (bl - 1))
                mg_low = 0
                for b_ in range(bl - 1):
                    bit = None if low is None else torch.tensor([(low >> b_) & 1])
                    mg_low |= int(cd.code(HALF, bit, "head")[0]) << b_
                mg = (1 << (bl - 1)) + mg_low
            val = -mg if sg else mg
        out[j] = pred + val
        last[k] = j
    return out


def head_steps(st: "FrameState", heads, r_ref: float, ground: bool) -> np.ndarray:
    """The heads' offset steps (rad): posQ / the laser's reference range (context.head_range on the dequantised cone
    slope a, as build_context sees it in the local arrays)."""
    k_ = np.array([h[0] for h in heads], dtype=np.int64)
    return st.posq / 1000.0 / np.broadcast_to(head_range(st.a[k_], r_ref, ground), (len(heads),))


def set_head_offsets(st: "FrameState", heads, kv: np.ndarray, Dh: np.ndarray):
    """The heads' offsets (rad) from their integer codes: k x step."""
    for (k, i, _, _), v, d_ in zip(heads, kv.tolist(), Dh.tolist()):
        st.head_off_flat[int(st.off[k]) + i] = v * d_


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


def lat_logp(model, z: torch.Tensor, lat_f: torch.Tensor, dv: torch.Tensor, st_lat: LatState | None,
             hz: torch.Tensor | None = None) -> torch.Tensor:
    """log2 probability of the lateral corrections dv (R, 3) as code_lateral codes them (an escape: its adaptive
    probability, the sign and ~4 bits of magnitude)."""
    if hz is None:                              # hz: the lateral trunk's output, when the caller reuses it
        hz = model.lat_trunk(torch.cat([z, lat_f.float()], 1))
    out = torch.zeros(len(dv), dtype=torch.float64, device=hz.device)
    dv = dv.to(hz.device)                       # 2026-12-18: the encoder's choice costs may run on the device
    prev = []
    for a_ in range(3):
        inp = torch.cat([hz] + [F.one_hot(c, 15).to(hz.dtype) for c in prev], 1)
        lp = F.log_softmax(model.lat_heads[a_](inp).double(), 1)
        v = dv[:, a_]
        cls = v.clamp(-7, 7) + 7
        if st_lat is not None and st_lat.edge:                     # HB-176: class (clamped), beyond flag, magnitude
            pb = st_lat.p_beyond(a_)
            lc = lp.gather(1, cls[:, None])[:, 0]
            out = out + torch.where(v.abs() < 7, lc, torch.where(v.abs() == 7, lc + math.log1p(-pb),
                                                                 lc + math.log(pb) - 4.0 * math.log(2.0)))
            prev.append(cls)
            continue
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
                   lat_state, win: float = 8.0, mdl=None):
    """Encoder only (HB-144): rewrite (vp_t, vt_true, mid_true) of the targets ne in place - the cheapest split of each
    return's voxel into (ray voxel, lateral correction) near the true projection, or, when another return also covers
    its voxel, any voxel of the frame's set on its ray with lateral 0. Costs: the model's range mass (log2; the
    normaliser is the same for all options of a return) + the lateral log2 probability.
    mdl (2026-12-18): the model's device copy - the candidates' lateral costs (B x C rows, twice per step) are computed
    there instead of on the CPU (they only rank the encoder's options, the coding itself stays on the CPU; any choice
    decodes), and the per-return decisions read NumPy arrays (the voxel counts are still updated in order). With
    --free the GPU encode took 6x the plain one (194 s against 34 s per frame next to a training run)."""
    if len(ne) == 0:
        return
    of, df = o_f[ne], d_f[ne]
    w = win * posq / 1000.0
    lo = (s_f[ne] - w).clamp(min=S0)
    hi = (s_f[ne] + w).clamp(max=S1)
    a_, b_, valid = ray_segments(of, df, lo, hi, posq)
    B, C = a_.shape
    mid = 0.5 * (a_ + b_)
    r = vox_at(mid, of, df, posq)                                          # (B, C, 3) candidate ray voxels
    lm = _lm(mix, ne, a_, b_) / math.log(2.0)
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
    dv_keep = (vt[:, None, :] - r).to(torch.int64)                         # same voxel, another split
    lm_ = model
    zne = z[ne]
    lf = lf.reshape(B * C, -1)
    if mdl is not None and next(mdl.parameters()).device.type != "cpu":
        lm_ = mdl
        dvc = next(mdl.parameters()).device
        zne, lf = zne.to(dvc), lf.to(dvc)                                  # B rows; expanded on the device
    zz = zne[:, None, :].expand(B, C, z.shape[1]).reshape(B * C, -1)
    hz = lm_.lat_trunk(torch.cat([zz, lf.float()], 1))                     # once for both sets of corrections
    lp_keep = lat_logp(lm_, zz, lf, dv_keep.reshape(-1, 3), lat_state, hz=hz).cpu().view(B, C)
    lp_zero = lat_logp(lm_, zz, lf, torch.zeros(B * C, 3, dtype=torch.int64), lat_state, hz=hz).cpu().view(B, C)
    small = dv_keep.abs().max(2).values <= 7
    inf = torch.full_like(lm, float("inf"))
    cost_keep = torch.where(valid & small, -(lm + lp_keep), inf)
    cost_move = torch.where(valid & torch.from_numpy(in_set), -(lm + lp_zero), inf)
    if lat_state is not None and getattr(lat_state, "canon", False):
        # HB-221: only canonical codes decode at their price - no other split of the same voxel, and a move only to a
        # candidate whose own (segment, 0) is canonical (the ray voxel at its centre's projection is itself)
        is_true = (r == vp_t[ne][:, None, :]).all(2)
        cost_keep = torch.where(is_true, cost_keep, inf)
        if lat_state.canon == 1 or lat_state.canon_tau > 0:   # mode 2 without tau: every (segment, 0) is canonical
            cen = (r * posq - OFF_MM) / 1000.0
            sp = ((cen - of[:, None, :]) * df[:, None, :]).sum(-1)
            rr = torch.round(((of[:, None, :] + sp[..., None] * df[:, None, :]) * 1000.0 + OFF_MM) / posq)
            ok0 = (rr == r).all(-1)
            if lat_state.canon == 2:          # tau: the ray name where the chord is long enough, else the centre's
                ok0 = ok0 | ray_named(r, of, df, posq, lat_state.canon_tau)
            cost_move = torch.where(ok0, cost_move, inf)
    vt_key = FreeState.pack(vt.to(torch.int64).numpy())
    # the decisions on NumPy (2026-12-18; the same choices as the loop over torch rows before)
    ar = np.arange(B)
    ne_np = ne.numpy()
    rn, vn = r.numpy(), valid.numpy()
    ckn, cmn = cost_keep.numpy(), cost_move.numpy()
    is_t = (rn == vp_t[ne].numpy()[:, None, :]).all(2) & vn
    has_t = is_t.any(1)                                                    # else keep the true split (not enumerated)
    c_true = ckn[ar, is_t.argmax(1)]
    jk = ckn.argmin(1)
    bk = ckn[ar, jk]
    jm = cmn.argmin(1)
    bm = cmn[ar, jm]
    for j in np.nonzero(has_t & ((bk < c_true - 1e-9) | (bm < c_true - 1e-9)))[0].tolist():
        g = int(ne_np[j])
        best, kind, c = float(bk[j]), "keep", int(jk[j])
        if fs.count.get(int(vt_key[j]), 0) >= 2 and float(bm[j]) < best:
            best, kind, c = float(bm[j]), "move", int(jm[j])
        if not (np.isfinite(best) and best < float(c_true[j]) - 1e-9):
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




# ------------------------------------------------------------------- the ray mode (HB-122, Spindle's condition)
class RayState:
    """Adaptive statistics of the ray mode's lateral steps (HB-122), shared by encoder and decoder: per axis (across the
    ray horizontally, then vertically) a 16-ary signed class (j + 7, 15 = escape) with integer counts per context (the
    decoded depth's octave x the azimuth spread's bin x the laser's previous return's step on that axis; five spread
    bins were worse on a crop, 2026-12-11: the counts adapt more slowly), updated after
    each wavefront step."""

    NCTX = 8 * 3 * 4

    def __init__(self):
        self.c = np.ones((2, self.NCTX, 16), dtype=np.int64)
        self.c[:, :, 7] = 2000                       # j = 0

    @staticmethod
    def ctx(depth: torch.Tensor, spread: torch.Tensor, pj: np.ndarray) -> np.ndarray:
        """pj: the previous return's |step| class on the axis (0, 1, 2: >= 2, 3: none)."""
        db = torch.clamp(torch.floor(torch.log2(depth.clamp_min(1.0))), 0, 7).to(torch.int64).numpy()
        sb = torch.clamp(torch.floor(spread), 0, 2).to(torch.int64).numpy()
        return (db * 3 + sb) * 4 + pj

    def cdfs(self, axis: int, ctx: np.ndarray) -> torch.Tensor:
        return torch.cat([cdf_from_counts(self.c[axis, k]) for k in ctx], 0) if len(ctx) else UNIFORM16[:0]

    def bits(self, axis: int, ctx: np.ndarray, j: torch.Tensor) -> torch.Tensor:
        """-log2 of the coded probability of steps j (|j| <= 7) in contexts ctx, as cdf_from_counts quantises it."""
        c = self.c[axis, ctx]                                                # (B, 16)
        cum = np.concatenate([np.zeros((len(ctx), 1), dtype=np.int64), np.cumsum(c, 1)], 1)
        full = (cum * (65536 - 16)) // cum[:, -1:] + np.arange(17)
        full[:, 16] = 65536
        sym = (j.clamp(-7, 7) + 7).numpy()
        wdt = full[np.arange(len(ctx)), sym + 1] - full[np.arange(len(ctx)), sym]
        return torch.from_numpy(16.0 - np.log2(wdt.astype(np.float64)))

    def update(self, axis: int, ctx: np.ndarray, sym: np.ndarray):
        np.add.at(self.c[axis], (ctx, sym), 16)
        for k in np.unique(ctx):
            if self.c[axis, k].sum() > 60000:
                np.maximum(self.c[axis, k] // 2, 1, out=self.c[axis, k])


def ray_frame(d_f: torch.Tensor):
    """Unit vectors across the ray: horizontal (e_h) and the third axis (e_v = d x e_h)."""
    eh = torch.stack([-d_f[:, 1], d_f[:, 0], torch.zeros_like(d_f[:, 0])], 1)
    eh = eh / eh.norm(dim=1, keepdim=True).clamp_min(1e-12)
    ev = torch.cross(d_f, eh, dim=1)
    return eh, ev


def cell_base(mix, w: float) -> torch.Tensor:
    """The start of each row's cell grid (ray mode): the grid is shifted so that the mean of the mixture's heaviest
    component falls at a cell centre (a sharp prediction then sits inside one cell), in [S0, S0 + w)."""
    lw, mu, _ = mix
    c0 = torch.exp(mu.gather(1, lw.argmax(1, keepdim=True))[:, 0]).cpu().double()
    return S0 + torch.remainder(c0 - 0.5 * w - S0, w)


def code_cells(cd, mix, w: float, k_true: torch.Tensor | None, base: torch.Tensor | None = None) -> torch.Tensor:
    """The depth cell k along the frame ray (ray mode): cells [base + k w, base + (k + 1) w), k < KC (base: per row,
    default S0); 16-ary refinement of the cell range by the mixture's masses until <= FINE_N cells remain, then the
    group of 16 and the cell (as code_range, with cells instead of voxel crossings). k_true: the encoder's cells, None:
    decode."""
    B = mix[0].shape[0]
    if B == 0:
        return torch.zeros(0, dtype=torch.int64)
    KC = int((S1 - S0) / w) - 1
    base = torch.full((B,), S0, dtype=torch.float64) if base is None else base
    lo = torch.zeros(B, dtype=torch.int64)
    hi = torch.full((B,), KC, dtype=torch.int64)
    jj = torch.arange(17, dtype=torch.int64)
    while True:
        act = ((hi - lo) > FINE_N).nonzero().flatten()
        if len(act) == 0:
            break
        l_, h_ = lo[act], hi[act]
        bnd = l_[:, None] + ((h_ - l_)[:, None] * jj[None]) // 16
        dep = base[act][:, None] + bnd.double() * w
        lm = _lm(mix, act, dep[:, :-1], dep[:, 1:])
        st = None if k_true is None else (bnd[:, 1:-1] <= k_true[act][:, None]).sum(1)
        s = cd.code(cdf_from_probs(probs_from_logmass(lm)), st, "cells")
        lo[act] = bnd.gather(1, s[:, None])[:, 0]
        hi[act] = bnd.gather(1, s[:, None] + 1)[:, 0]
    n = hi - lo
    J = max(int(n.max()), 1)
    kk = lo[:, None] + torch.arange(J)[None]
    valid = kk < hi[:, None]
    da = base[:, None] + kk.double() * w
    lm = _lm(mix, None, da, da + w)
    lm = torch.where(valid, lm, torch.full_like(lm, -float("inf")))
    idx_true = None if k_true is None else k_true - lo
    G = (n + 15) // 16
    grp = torch.zeros(B, dtype=torch.int64)
    multi = (G > 1).nonzero().flatten()
    if len(multi):
        Gm = int(G[multi].max())
        pm = probs_from_logmass(lm[multi])
        gp = torch.stack([pm[:, 16 * g:16 * (g + 1)].sum(1) for g in range(Gm)], 1)
        grp[multi] = cd.code(cdf_from_probs(gp), None if idx_true is None else idx_true[multi] // 16, "cells")
    need = (n > 1).nonzero().flatten()
    sel = torch.zeros(B, dtype=torch.int64)
    if len(need):
        g16 = grp[need][:, None] * 16 + torch.arange(16)[None]
        lmg = lm[need].gather(1, g16.clamp(max=J - 1))
        lmg = torch.where(g16 < n[need][:, None], lmg, torch.full_like(lmg, -float("inf")))
        wt = None if idx_true is None else idx_true[need] - grp[need] * 16
        sel[need] = grp[need] * 16 + cd.code(cdf_from_probs(probs_from_logmass(lmg)), wt, "cells")
    return lo + sel

_DV27 = torch.tensor([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)], dtype=torch.int64)


def choose_symbols_tol(model, mix, z, o_f, d_f, lat_base, s_f, p_pts, vt_true, vp_t, mid_true, ne, posq, lat_state,
                       tol: float):
    """Encoder only (HB-122, 2026-12-11, Spindle's condition): every decoded point within tol (m) of its original. For
    each return of ne, among the voxels (ray voxel r, lateral correction dv in {-1, 0, 1}^3) whose centre is within
    tol of the point, send the pair the model finds cheapest (range mass + lateral probability, as choose_symbols);
    rewrite (vp_t, vt_true, mid_true) in place. The true voxel stays admissible for posQ <= 2 tol / sqrt(3); a return
    with no enumerated admissible pair keeps its default. Returns the number of returns whose voxel changed."""
    if len(ne) == 0:
        return 0
    of, df = o_f[ne], d_f[ne]
    w = tol + posq / 1000.0
    lo = (s_f[ne] - w).clamp(min=S0)
    hi = (s_f[ne] + w).clamp(max=S1)
    a_, b_, valid = ray_segments(of, df, lo, hi, posq)
    B, C = a_.shape
    mid = 0.5 * (a_ + b_)
    r = vox_at(mid, of, df, posq)                                          # (B, C, 3)
    lm = _lm(mix, ne, a_, b_) / math.log(2.0)
    lm = torch.where(valid, lm, torch.full_like(lm, -float("inf")))
    cand = r[:, :, None, :] + _DV27[None, None].double()                    # (B, C, 27, 3)
    cen = (cand * posq - OFF_MM) / 1000.0
    dist = (cen - p_pts[ne][:, None, None, :]).norm(dim=3)
    adm = (dist <= tol) & valid[..., None] & torch.isfinite(lm)[..., None]
    bi, ci, ji = adm.nonzero(as_tuple=True)
    if len(bi) == 0:
        return 0
    pos = of[bi] + mid[bi, ci, None] * df[bi]
    frac = ((pos * 1000.0 + OFF_MM) / posq - r[bi, ci]).clamp(-1, 1)
    smid = mid[bi, ci].clamp_min(0.5)
    base = lat_base[ne][bi]
    lf = torch.cat([frac, base[:, 3:6], (torch.log(smid) / 4.0)[:, None], base[:, 7:]], 1)
    lp = lat_logp(model, z[ne][bi], lf, _DV27[ji], lat_state)
    cost = torch.full((B, C * 27), float("inf"), dtype=torch.float64)
    cost[bi, ci * 27 + ji] = -(lm[bi, ci] + lp)
    best = cost.argmin(1)
    ok = torch.isfinite(cost.gather(1, best[:, None])[:, 0])
    cb, jb = best // 27, best % 27
    rows = ok.nonzero().flatten()
    g = ne[rows]
    newv = r[rows, cb[rows]] + _DV27[jb[rows]].double()
    changed = int((newv != vt_true[g]).any(1).sum())
    vp_t[g] = r[rows, cb[rows]]
    vt_true[g] = newv
    mid_true[g] = mid[rows, cb[rows]]
    return changed

_DEV_MODELS: dict = {}


def on_device(model, device):
    """A copy of the model on the device, cached (the original stays where it is). None / cpu: the model itself."""
    if device is None or torch.device(device).type == "cpu":
        return model
    key = (id(model), str(device))
    if key not in _DEV_MODELS or _DEV_MODELS[key][0] is not model:
        _DEV_MODELS[key] = (model, copy.deepcopy(model).to(device).eval())
    return _DEV_MODELS[key][1]


def code_geometry(cd, model, kw: dict, st: FrameState, p_true: list[np.ndarray] | None, stats: dict, fb=None,
                  free: bool = False, device=None, tol: float | None = None, ray: tuple | None = None):
    """fb: (base model, its context kw) for the neighbour-surprise feature (HB-114, decodable form: the base model's bits
    of every point from its decoded voxel centre, stored after the point is decoded). free (encoder only, HB-144): the
    encoder's choices of the module docstring. device (2026-12-11): where the context, the trunk and the mixture are
    computed (e.g. "cuda"; the coder, the range stages and the lateral heads stay on the CPU). The arithmetic differs
    from the CPU's, so a stream decodes only with the device type it was encoded with."""
    dev = None if device is None or torch.device(device).type == "cpu" else torch.device(device)
    mdl = on_device(model, dev)
    rows = [o for o, _ in kw["rows_above"]]
    hist = 72 if (kw.get("hyp") or kw.get("selfsim")) else HIST
    lat_state = LatState(edge=bool(kw.get("lat_edge")),         # HB-176: the escape from the model's edge classes
                         canon=int(kw.get("lat_canon") or 0),    # HB-221: renormalise over the canonical codes
                         canon_tau=float(kw.get("lat_canon_tau") or 0.0))
    ray_state = RayState()
    fs = FreeState(p_true, st.posq) if (free and p_true is not None) else None
    posq = st.posq
    n_steps = 0
    t_start = time.perf_counter()
    S = int(kw.get("sectors", 0) or 0)
    if kw.get("bands"):                            # HB-164: laser bands advanced in parallel (the model's setting)
        st.set_bands(kw["bands"])
    if S > 1:                                      # HB-151: S independent chains per laser, all advanced each step
        st.set_sectors(S, float(kw.get("stagger", 0.0) or 0.0))   # HB-179: brick-laid with bands
    if st.prev_pre is not None and dev is not None:   # inter: the placed previous scan on the device, once per frame
        st.prev_pre = to_dev(st.prev_pre, dev)
    st.row_key = str(kw.get("row_key", "nominal"))  # HB-170: the rows-above windows by decoded azimuths
    n_done = 0
    while n_done < int(st.n.sum()):
        if stats.get("progress") and n_steps % 500 == 0:
            print(f"  [{stats['progress']}] step {n_steps}: {n_done} / {int(st.n.sum())} points, "
                  f"{time.perf_counter() - t_start:.0f} s", flush=True)
        targets = st.ready_targets(rows)
        assert targets, "wavefront deadlock"
        n_steps += 1
        tk = np.array([k for k, _ in targets], dtype=np.int64)
        ti = np.array([i for _, i in targets], dtype=np.int64)
        tg = st.off[tk] + ti                                   # flat indices of the targets
        b, tpos, (gl, gi) = local_batch(st, targets, rows, hist, with_ids=True)
        if dev is not None:
            b = {k_: to_dev(v_, dev) for k_, v_ in b.items()}
            tpos = tpos.to(dev)
        with torch.no_grad():
            # the targets' rows only (2026-12-11: query; the rest of the local array is their decoded neighbours)
            ctx = build_context(b, posq, **kw, return_internal=True, query=tpos)
            tq = torch.arange(len(targets), device=tpos.device)
            if fb is not None:                     # the neighbours' stored base bits as one more slot feature
                nb_ = ctx["nb"].cpu().numpy()
                Mloc = len(gl)
                inside = nb_ < Mloc
                nbc = np.clip(nb_, 0, Mloc - 1)
                vals = st.fbb_flat[st.off[gl] + gi][nbc]
                f = np.where(ctx["ok"].cpu().numpy() & inside, np.clip(vals / 8.0, 0, 4), 0.0).astype(np.float32)
                ctx = dict(ctx)
                ctx["f_slot"] = torch.cat([ctx["f_slot"], torch.from_numpy(f)[..., None].to(ctx["f_slot"].device)], 2)
            msg = bool(getattr(model, "messages", False))
            if msg:                                # HB-181: each slot reads its neighbour's stored message
                nb_ = ctx["nb"].cpu().numpy()
                Mloc = len(gl)
                inside = nb_ < Mloc
                vals = st.msg_flat[st.off[gl] + gi][np.clip(nb_, 0, Mloc - 1)]
                fm = np.where((ctx["ok"].cpu().numpy() & inside)[..., None], vals, 0.0).astype(np.float32)
                fs_ = ctx["f_slot"]
                ctx0 = dict(ctx)
                ctx0["f_slot"] = torch.cat([fs_, torch.zeros(fs_.shape[0], fs_.shape[1], MSG_G, dtype=fs_.dtype,
                                                             device=fs_.device)], 2)
                ctx = dict(ctx)
                ctx["f_slot"] = torch.cat([fs_, torch.from_numpy(fm).to(fs_.device)], 2)
                mix0, _ = mixture(mdl, ctx0, tq)   # the message-free pass: the targets' own messages after decoding
            mix, z = mixture(mdl, ctx, tq)
            it = ctx["int"]
            o_f, d_f, spread = it["o_f"], it["d_f"], it["spread"]
            if dev is not None:                    # the mixture stays on the device (log_mass runs there)
                z, o_f, d_f, spread = z.cpu(), o_f.cpu(), d_f.cpu(), spread.cpu()
            mid_true = vt_true = None
            if p_true is not None:
                pt = torch.from_numpy(np.stack([p_true[k][i] for k, i in targets]))
                if kw.get("split", "point") in ("center", "ray"):   # HB-145: the voxel centre's projection (as training)
                    s_f = (((torch.round((pt * 1000.0 + OFF_MM) / posq) * posq - OFF_MM) / 1000.0 - o_f) * d_f).sum(1)
                else:
                    s_f = ((pt - o_f) * d_f).sum(1)
                vp_t = vox_at(s_f[:, None], o_f, d_f, posq)[:, 0]
                tin, tout = seg_of(vp_t[:, None], o_f, d_f, posq)
                mid_true = 0.5 * (tin[:, 0] + tout[:, 0])
                vt_true = torch.round((pt * 1000.0 + OFF_MM) / posq)
                if lat_state.canon == 2 or kw.get("split") == "ray":   # HB-221 ray first: (own segment, 0)
                    onr = ray_named(vt_true[:, None], o_f, d_f, posq, lat_state.canon_tau)[:, 0]
                    if onr.any():
                        ti_, to_ = seg_of(vt_true[onr][:, None], o_f[onr], d_f[onr], posq)
                        vp_t[onr] = vt_true[onr]
                        tin[onr], tout[onr] = ti_, to_
                        mid_true[onr] = 0.5 * (ti_[:, 0] + to_[:, 0])
                        s_f = s_f.clone()
                        s_f[onr] = mid_true[onr]
            # escape (2026-12-09): a point the predicted ray cannot reach (behind its apex or beyond S1 - 4 of 2.8 M
            # test points, a frame whose laser split merged two lasers - or a degenerate segment) is sent as its raw
            # voxel; the flag costs ~3.5e-4 bit for the others (16-symbol CDF floor)
            B = len(targets)
            esc_t = None
            if p_true is not None:
                esc_t = ~((s_f >= S0) & (s_f < S1) & (tout[:, 0] - tin[:, 0] > 1e-9) & torch.isfinite(mid_true))
                esc_t = esc_t.to(torch.int64)
            if fs is not None or (tol is not None and p_true is not None):
                dprev0, okp0 = st.dprev_flat(tg, ti)
                z0 = torch.zeros(B, 1, dtype=torch.float64)
                lat_base = torch.cat([z0, z0, z0, d_f.abs(), z0, dprev0, okp0[:, None], spread[:, None]], 1)
                if tol is not None:                # HB-122: any voxel within tol of the point (Spindle's condition)
                    stats["tol_changed"] = stats.get("tol_changed", 0) + choose_symbols_tol(
                        model, mix, z, o_f, d_f, lat_base, s_f, pt, vt_true, vp_t, mid_true,
                        (esc_t == 0).nonzero().flatten(), posq, lat_state, tol)
                else:
                    choose_symbols(model, fs, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, mid_true,
                                   (esc_t == 0).nonzero().flatten(), posq, lat_state, mdl=mdl)
            def voxel_symbols(V: torch.Tensor):
                """The voxel symbols (escape flag, ray voxel, lateral correction) of the targets V (all of them but
                the ray mode's cells); the same calls in the same order as before 2026-12-11 for V = all."""
                BV = len(V)
                vpV = torch.zeros(BV, 3, dtype=torch.float64)
                dvV = torch.zeros(BV, 3, dtype=torch.int64)
                if BV == 0:
                    return vpV, dvV
                escV = cd.code(ESC_CDF.expand(BV, -1), None if esc_t is None else esc_t[V], "range").bool()
                neV = (~escV).nonzero().flatten()
                G = V[neV]
                if len(neV):
                    mix_ne = tuple(x_[G.to(x_.device)] for x_ in mix)
                    rw = None
                    if lat_state.canon and int(kw.get("lat_canon_rng", 0)) > 0:      # HB-221's range stage
                        dpr, okr = st.dprev_flat(tg[V.numpy()][neV.numpy()], ti[V.numpy()][neV.numpy()])
                        rest = torch.cat([d_f[G].abs(), dpr, okr[:, None], spread[G][:, None]], 1)
                        rw = (model, z[G], rest, int(kw["lat_canon_rng"]), lat_state.canon, lat_state.canon_tau)
                    vpV[neV] = code_range(cd, mix_ne, o_f[G], d_f[G], posq, None if mid_true is None else mid_true[G],
                                          rw=rw)
                eiV = escV.nonzero().flatten()
                for ax in range(3):
                    if len(eiV):
                        v = None if vt_true is None else vt_true[V[eiV], ax].to(torch.int64)
                        vpV[eiV, ax] = code_uint(cd, v, len(eiV), "range").double()
                if p_true is not None:
                    assert torch.equal(vpV[neV], vp_t[G]), "range coding did not recover the ray voxel"
                stats["escapes"] = stats.get("escapes", 0) + len(eiV)
                oV, dV = o_f[V], d_f[V]
                tin, tout = seg_of(vpV[:, None], oV, dV, posq)
                tin, tout = tin[:, 0], tout[:, 0]
                mid = oV + (0.5 * (tin + tout))[:, None] * dV
                frac = ((mid * 1000.0 + OFF_MM) / posq - vpV).clamp(-1, 1)
                Vn = V.numpy()
                dprev, okp = st.dprev_flat(tg[Vn], ti[Vn])
                smid = (0.5 * (tin + tout)).clamp_min(0.5)
                lat_f = torch.cat([frac, dV.abs(), torch.log(smid)[:, None] / 4.0, dprev, okp[:, None],
                                   spread[V][:, None]], 1)
                if len(neV):
                    dv_true = None if vt_true is None else (vt_true[G] - vpV[neV]).to(torch.int64)
                    dvV[neV] = code_lateral(cd, model, z[G], lat_f[neV], dv_true, lat_state,
                                            canon=(o_f[G], d_f[G], vpV[neV], posq) if lat_state.canon else None)
                return vpV, dvV

            if ray is None:
                vp, dv = voxel_symbols(torch.arange(B))
                vt = vp.to(torch.int64) + dv
            else:
                # HB-122 ray mode (stream LATR): every return is placed near its predicted ray: a depth cell (width w)
                # along the ray and a lateral step (ql) across it on two axes - Spindle's (range + two small angle
                # corrections) with the learned mixture for the depth. w = 2 sqrt(tau^2 - 2 (ql / 2)^2): every
                # quantised lateral offset leaves a cell within tau. Rays that cannot reach keep the raw voxel (posq).
                tau, w, ql_h, ql_v = ray
                KC = int((S1 - S0) / w) - 1
                gbase = cell_base(mix, w)                 # each row's grid start (the mixture's main mode centred)
                eh, ev = ray_frame(d_f)
                k_t = jh_t = jv_t = None
                escR_t = None
                # the laser's previous return's steps (decoded; 3 = none: first return or another sector)
                has = ti > 0
                if st.sec is not None:
                    has[has] = st.sec_flat[tg[has] - 1] == st.sec_flat[tg[has]]
                pjl = np.full((B, 2), 3, dtype=np.int64)
                pjl[has] = np.minimum(np.abs(st.jl_flat[tg[has] - 1]), 2)
                if p_true is not None:
                    # the encoder's choice (RDO): lateral steps in {0, the rounded offset} per axis x the 3 cells
                    # around the projection, the cheapest within tau (cell mass + the lateral steps' coded bits)
                    s_t = ((pt - o_f) * d_f).sum(1)
                    r = pt - o_f - s_t[:, None] * d_f
                    jr = torch.stack([torch.round((r * eh).sum(1) / ql_h), torch.round((r * ev).sum(1) / ql_v)], 1).to(torch.int64)
                    kc = torch.floor((s_t - gbase) / w).to(torch.int64)
                    cands_k = torch.stack([kc - 1, kc, kc + 1], 1).clamp(0, KC - 1)                       # (B, 3)
                    cen_d = gbase[:, None] + (cands_k.double() + 0.5) * w
                    lmc = _lm(mix, None, cen_d - 0.5 * w, cen_d + 0.5 * w) / math.log(2.0)              # (B, 3)
                    best_cost = torch.full((B,), float("inf"), dtype=torch.float64)
                    k_t = cands_k[:, 1].clone()
                    jh_t = jr[:, 0].clone()
                    jv_t = jr[:, 1].clone()
                    lat_opts = (lambda j_: (j_,)) if os.environ.get("PCC_RAY_NO_LATRDO") else \
                        (lambda j_: (j_, torch.zeros_like(j_)))
                    for jh_c in lat_opts(jr[:, 0]):
                        for jv_c in lat_opts(jr[:, 1]):
                            lat = ql_h * jh_c.double()[:, None] * eh + ql_v * jv_c.double()[:, None] * ev
                            for ci in range(3):
                                dep = cen_d[:, ci]
                                pc = o_f + dep[:, None] * d_f + lat
                                ok = ((pc - pt).norm(dim=1) <= tau * (1.0 - 1e-9)) & torch.isfinite(lmc[:, ci])
                                cx = RayState.ctx(dep, spread, pjl[:, 0]), RayState.ctx(dep, spread, pjl[:, 1])
                                bl = ray_state.bits(0, cx[0], jh_c) + ray_state.bits(1, cx[1], jv_c)
                                bl = bl + 20.0 * ((jh_c.abs() > 7) | (jv_c.abs() > 7)).double()
                                cost = torch.where(ok, -lmc[:, ci] + bl, torch.full_like(bl, float("inf")))
                                better = cost < best_cost
                                best_cost = torch.where(better, cost, best_cost)
                                k_t = torch.where(better, cands_k[:, ci], k_t)
                                jh_t = torch.where(better, jh_c, jh_t)
                                jv_t = torch.where(better, jv_c, jv_t)
                    escR_t = (~(torch.isfinite(best_cost) & (s_t > gbase) & (s_t < S1 - w))).to(torch.int64)
                escR = cd.code(ESC_CDF.expand(B, -1), escR_t, "range").bool()
                C = (~escR).nonzero().flatten()
                E = escR.nonzero().flatten()
                kC = code_cells(cd, tuple(x_[C.to(x_.device)] for x_ in mix), w, None if k_t is None else k_t[C],
                                gbase[C])
                depth = gbase[C] + (kC.double() + 0.5) * w
                Cn = C.numpy()
                jj = []
                for ax_, jt in ((0, jh_t), (1, jv_t)):
                    cx = RayState.ctx(depth, spread[C], pjl[Cn, ax_])
                    sym_t = None if jt is None else torch.where(jt[C].abs() <= 7, jt[C] + 7, torch.full_like(jt[C], 15))
                    sym = cd.code(ray_state.cdfs(ax_, cx), sym_t, "lateral")
                    j_ = sym - 7
                    big = (sym == 15).nonzero().flatten()
                    if len(big):
                        vt_ = None if jt is None else jt[C][big]
                        sg = cd.code(cdf_from_probs(torch.full((len(big), 2), 0.5, dtype=torch.float64)),
                                     None if vt_ is None else (vt_ < 0).to(torch.int64), "lateral")
                        mg = code_uint(cd, None if vt_ is None else vt_.abs() - 8, len(big), "lateral")
                        j_[big] = torch.where(sg == 1, -(mg + 8), mg + 8)
                    ray_state.update(ax_, cx, sym.numpy())
                    jj.append(j_)
                st.jl_flat[tg[Cn], 0] = jj[0].numpy()
                st.jl_flat[tg[Cn], 1] = jj[1].numpy()
                if "debug" in stats:                       # diagnostics: per coded return (depth, previous step, steps)
                    stats["debug"].append(np.stack([depth.numpy(), pjl[Cn, 0].astype(np.float64), jj[0].numpy(),
                                                    jj[1].numpy(), spread[C].numpy(), ti[Cn].astype(np.float64)], 1))
                stats["lat_nz_h"] = stats.get("lat_nz_h", 0) + int((jj[0] != 0).sum())
                stats["lat_nz_v"] = stats.get("lat_nz_v", 0) + int((jj[1] != 0).sum())
                pf = torch.zeros(B, 3, dtype=torch.float64)
                pf[C] = (o_f[C] + depth[:, None] * d_f[C]
                         + ql_h * jj[0].double()[:, None] * eh[C] + ql_v * jj[1].double()[:, None] * ev[C])
                vp = torch.zeros(B, 3, dtype=torch.float64)
                for ax in range(3):                       # unreachable rays: the raw voxel at posq
                    if len(E):
                        v = None if p_true is None else torch.round((pt[E, ax] * 1000.0 + OFF_MM) / posq).to(torch.int64)
                        vp[E, ax] = code_uint(cd, v, len(E), "range").double()
                pf[E] = (vp[E] * posq - OFF_MM) / 1000.0
                vC = torch.round((pf[C] * 1000.0 + OFF_MM) / posq)
                vp[C] = vC                                # contexts: the decoded point's voxel (lateral 0)
                vt = vp.to(torch.int64)
                if p_true is not None:
                    assert float((pf - pt).norm(dim=1).max()) <= tau + 1e-9, "ray mode: a point beyond tau"
                st.pf_flat[tg] = pf.numpy()
                stats["cells"] = stats.get("cells", 0) + len(C)
                stats["ray_escapes"] = stats.get("ray_escapes", 0) + len(E)
        st.vp_flat[tg] = vp.to(torch.int64).numpy()
        st.vt_flat[tg] = vt.numpy()
        st.set_thd_flat(tg)
        if msg:                                    # HB-181: the targets' messages from their decoded ray voxels
            assert ray is None, "HB-181 messages: not with the ray mode"
            tin_m, tout_m = seg_of(vp.double()[:, None], o_f, d_f, posq)
            lo_m = torch.log(tin_m[:, 0].clamp_min(1e-4))
            hi_m = torch.maximum(torch.log(tout_m[:, 0].clamp_min(2e-4)), lo_m + 1e-9)
            lw0, mu0, sc0 = mix0
            dvm = lw0.device
            lp0 = log_bin_prob(lo_m.to(dvm), hi_m.to(dvm), mu0, torch.log(sc0))
            post = torch.softmax(lw0 + lp0, 1) @ msg_groups(model, ctx["slot_kind"]).to(dvm, lw0.dtype)
            post = torch.nan_to_num(post, nan=0.0)                 # an escaped return's segment may be empty
            st.msg_flat[tg] = post.cpu().numpy()
        if kw.get("geo_surprise"):                 # the points' own prediction errors (as build_context computes them)
            mm_ = torch.from_numpy(np.broadcast_to(st.m, (len(tg), 6)).copy())
            tt_ = None if st.tt_flat is None else torch.from_numpy(st.tt_flat[tg])
            qd_ = undo_motion(mm_, torch.from_numpy(st.cen(st.vt_flat[tg])), tt=tt_)
            st.res_flat[tg] = geo_error(qd_, it["o"].cpu(), it["d"].cpu(), torch.log(it["shat"].cpu())).numpy()
        if fb is not None:                         # the base model's bits of the points just decoded (their voxels)
            base, bkw = fb
            bkw = with_tiling(bkw, kw)             # 2026-12-14: under the main model's cuts (as training)
            bb, btpos = local_batch(st, targets, rows, hist, target_decoded=True)
            if dev is not None:
                bb = {k_: to_dev(v_, dev) for k_, v_ in bb.items()}
                btpos = btpos.to(dev)
            # the targets and their previous rows (lat_f's previous-firing correction, as the full computation)
            qb = torch.unique(torch.cat([btpos, (btpos - 1).clamp_min(0)]))
            with torch.no_grad():
                bits_b = on_device(base, dev)(build_context(bb, posq, **bkw, query=qb)).float()
                bits_b = bits_b[torch.searchsorted(qb, btpos)].cpu().numpy()
            st.fbb_flat[tg] = bits_b
        st.done_flat[tg] = True
        st.note_decoded(tg)                        # HB-170: the decoded azimuths for the window placement
        if S > 1:
            np.add.at(st.ptr, (tk, np.array([int(st.sec[k][i]) for k, i in targets], dtype=np.int64)), 1)
        else:
            np.add.at(st.dec, tk, 1)
        n_done += len(targets)
    stats["steps"] = n_steps
    if fs is not None:
        stats["moved"], stats["resplit"] = fs.moved, fs.resplit
    if lat_state.canon and p_true is not None:
        stats["canon_miss"] = lat_state.canon_miss                   # HB-221: should stay 0


# ------------------------------------------------------------------------------------------------- entry points
# --- HB-194 (2026-12-19): the compact header ---------------------------------------------------------------------
# The per-laser side information (n_k, th0_k, a_k, c_k: 8 bytes x 64 = 512 of KITTI's ~548 header bytes, 0.033 bpp;
# nuScenes ~300 bytes on ~25k points, 0.096 bpp) coded against the sensor's constants: the same int16 codes (so the
# decoder's values, the model's inputs and the payload are unchanged), each field either raw (16 bits per value) or as
# signed Exp-Golomb residuals (n_k: from n_{k-1}; th0_k - th0_0: from the table's median; a_k, c_k: from the table's
# medians) - one bit per field says which, so another sensor costs at most 4 bits more than the raw header. The tables
# (src/pcc/lattice/header_tables/<name>.json: medians and Exp-Golomb orders) are fit on training sequences only
# (scripts/lattice/fit_header_tables.py). Flagged by the high bit of the K byte, then a table id byte.
HDR_TABLES = {1: "kitti_hdl64_h0", 2: "kitti_hdl64_h026", 3: "nusc_hdl32"}
_HDR_CACHE: dict = {}


def hdr_table(tid: int) -> dict:
    if tid not in _HDR_CACHE:
        import json
        _HDR_CACHE[tid] = json.loads((Path(__file__).parent / "header_tables" / f"{HDR_TABLES[tid]}.json").read_text())
    return _HDR_CACHE[tid]


def hdr_table_id(name) -> int | None:
    if not name:
        return None
    ids = {v: k for k, v in HDR_TABLES.items()}
    assert name in ids, f"unknown header table {name}"
    return ids[name]


def _wrap_i16(v: int) -> int:
    return (int(v) + 32768) % 65536 - 32768


def eg_len(v: int, k: int) -> int:
    """Bits of the signed (zigzag) Exp-Golomb code of order k."""
    z = 2 * v if v >= 0 else -2 * v - 1
    nb = (z + (1 << k)).bit_length()
    return 2 * nb - 1 - k


class BitW:
    def __init__(self):
        self.acc, self.n = 0, 0

    def put(self, v: int, nb: int):
        if nb > 0:
            self.acc = (self.acc << nb) | (int(v) & ((1 << nb) - 1))
            self.n += nb

    def eg(self, v: int, k: int):
        z = 2 * v if v >= 0 else -2 * v - 1
        x = z + (1 << k)
        nb = x.bit_length()
        self.put(0, nb - 1 - k)
        self.put(x, nb)

    def bytes(self) -> bytes:
        pad = (-self.n) % 8
        return (self.acc << pad).to_bytes((self.n + pad) // 8, "big") if self.n else b""


class BitR:
    def __init__(self, data: bytes, off: int):
        self.data, self.pos = data, 8 * off

    def bit(self) -> int:
        b = (self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1
        self.pos += 1
        return b

    def get(self, nb: int) -> int:
        v = 0
        for _ in range(nb):
            v = (v << 1) | self.bit()
        return v

    def eg(self, k: int) -> int:
        zeros = 0
        while self.bit() == 0:
            zeros += 1
        x = (1 << (zeros + k)) | self.get(zeros + k)
        z = x - (1 << k)
        return z // 2 if z % 2 == 0 else -(z + 1) // 2

    def end(self) -> int:
        return (self.pos + 7) // 8


def _field(w: BitW, vals: list[int], res: list[int], k: int):
    """One field: raw 16-bit values or Exp-Golomb residuals, whichever is shorter (1 bit says which)."""
    if sum(eg_len(r, k) for r in res) < 16 * len(vals):
        w.put(1, 1)
        for r in res:
            w.eg(r, k)
    else:
        w.put(0, 1)
        for v in vals:
            w.put(v & 0xFFFF, 16)


def compact_side(st: FrameState, tid: int) -> bytes:
    T = hdr_table(tid)
    K = st.K
    w = BitW()
    n = [int(x) for x in st.n]
    w.put(n[0], 16)
    _field(w, n[1:], [n[k] - n[k - 1] for k in range(1, K)], T["k_n"])
    th = [int(x) for x in st.codes[0]]
    w.put(th[0], 16)
    _field(w, th[1:], [_wrap_i16(th[k] - th[0]) - T["med_dth0"][k - 1] for k in range(1, K)], T["k_th"])
    a = [int(x) for x in st.codes[1]]
    _field(w, a, [a[k] - T["med_a"][k] for k in range(K)], T["k_a"])
    c = [int(x) for x in st.codes[2]]
    _field(w, c, [c[k] - T["med_c"][k] for k in range(K)], T["k_c"])
    return w.bytes()


def read_compact_side(stream: bytes, off: int, K: int, tid: int):
    """-> counts, (th0, a, c) int16 arrays, the offset after the field bits."""
    T = hdr_table(tid)
    r = BitR(stream, off)

    def s16(v):
        return v - 65536 if v >= 32768 else v

    def field(K_, k, base):
        if r.bit():
            return [base(i, r.eg(k)) for i in range(K_)]
        return [s16(r.get(16)) for _ in range(K_)]
    n = [r.get(16)]
    if r.bit():
        for _ in range(K - 1):
            n.append(n[-1] + r.eg(T["k_n"]))
    else:
        n += [r.get(16) for _ in range(K - 1)]
    th0_0 = s16(r.get(16))
    th = [th0_0] + field(K - 1, T["k_th"], lambda i, e: _wrap_i16(th0_0 + e + T["med_dth0"][i]))
    a = field(K, T["k_a"], lambda i, e: e + T["med_a"][i])
    c = field(K, T["k_c"], lambda i, e: e + T["med_c"][i])
    arrs = [np.asarray(x, dtype=np.int64).astype(np.int16) for x in (th, a, c)]
    return n, arrs, r.end()


def header_bytes(st: FrameState, magic: bytes = MAGIC, table: int | None = None) -> bytes:
    if table is not None and st.K == int(hdr_table(table)["K"]):     # HB-194: the compact header
        h = magic + struct.pack("<HBB", int(round(st.posq)), st.K | 0x80, table)
        h += compact_side(st, table)
        h += struct.pack("<B", st.side_scale[0] | (st.side_scale[1] << 4))
        h += np.asarray(st.m, dtype=np.float32).tobytes()
        if st.unit is not None:
            h += struct.pack("<f", st.unit)
        return h
    h = magic + struct.pack("<HB", int(round(st.posq)), st.K)
    h += struct.pack(f"<{st.K}H", *[int(x) for x in st.n])
    for arr in st.codes:
        h += np.asarray(arr, dtype="<i2").tobytes()
    h += struct.pack("<B", st.side_scale[0] | (st.side_scale[1] << 4))     # the cone codes' scale (2026-12-17)
    h += np.asarray(st.m, dtype=np.float32).tobytes()
    if st.unit is not None:                                  # LATN: the azimuth per firing
        h += struct.pack("<f", st.unit)
    return h


def encode(model, kw: dict, b: dict, posq: float, fb=None, free: bool = False, lead: int | None = None,
           device=None, tol: float | None = None, ray_tau: float | None = None,
           ray_lat: float = 0.012, ray_lat_v: float | None = None, side_all: dict | None = None,
           prev_masks: dict | None = None) -> tuple[bytes, dict]:
    """b: one frame from LatticeFrames (p, laser, u, th0, m, a, c). Returns the bitstream and statistics. free: the
    encoder's choices (HB-144; same decoder). device: see code_geometry (decode with the same device type). tol (m,
    HB-122): the encoder may send any voxel within tol of each point (Spindle's condition; same decoder). ray_tau (m,
    HB-122, stream LATR): the ray mode - every point within ray_tau of its original: a depth cell along its predicted ray
    (width 2 sqrt(ray_tau^2 - 2 (ray_lat / 2)^2)) and lateral steps of ray_lat across it (decode returns positions).
    side_all (HB-199, the laser-split hybrid, 2026-12-19): dict(th0, a, c) of every laser of the scan (K = their length);
    b may hold only the top lasers' returns - the others are sent with no returns (n_k = 0), so one header carries every
    laser's cones and the octree part of the hybrid reads them from it. None: the lasers of b (unchanged).
    prev_masks (HB-208, 2026-12-21; nuScenes only): dict(f0, u[, shift]) - the previous sweep's return masks as its
    decoder returns them (decode's stats["masks"]); the return mask is then coded with them as context where that is
    cheaper on the frame (stream LATM, decoded only with the same prev_masks; else LATN). None: LATN (unchanged)."""
    torch.set_num_threads(1)
    if prev_masks is not None:
        assert "unit" in b and ray_tau is None, "prev_masks (HB-208): the nuScenes voxel stream only"
    if kw.get("geo_surprise") and ray_tau is not None:
        raise NotImplementedError("geo_surprise with the ray mode: the decoded positions are not voxel centres")
    t0 = time.perf_counter()
    p = b["p"].numpy()
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1 if side_all is None else int(len(side_all["a"]))
    assert len(laser) == 0 or int(laser.max()) < K, "side_all: fewer lasers than the returns' laser indices"
    counts = [int((laser == k).sum()) for k in range(K)]
    idx = [np.where(laser == k)[0] for k in range(K)]
    if side_all is None:
        th0 = np.array([b["th0"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
        a = np.array([b["a"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
        c = np.array([b["c"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    else:                                      # HB-199: every laser's side information, returns or not
        th0, a, c = (np.asarray(side_all[k_], dtype=np.float64).copy() for k_ in ("th0", "a", "c"))
    m = b["m"].numpy()[0]
    u_list = [b["u"].numpy()[ix].astype(np.int64) for ix in idx]
    unit = float(b["unit"].numpy()[0]) if "unit" in b else None       # nuScenes (ADR-0016): stream LATN
    ka, kc = side_scales(a, c)
    assert not (kw.get("h_off") and kw.get("units")), "h_off (HB-192): the data's units only (not HB-177's choice)"
    if kw.get("h_off"):
        assert "h" in b, "h_off: the frame must come from LatticeFrames(h_off) (units from the firing azimuths)"
    if kw.get("units") and unit is None:       # HB-177: the encoder's units (KITTI; nuScenes sends firing units)
        u_true = u_list
        u_list = choose_units(p, idx, m, counts, start_units(quant_side(th0, a, c, ka, kc)[0]), kw["units"], posq,
                              u_list)
        stats_units = dict(units_changed=int(sum(int((x != y).sum()) for x, y in zip(u_list, u_true))))
    else:
        stats_units = {}
    st = FrameState(posq, counts, *quant_side(th0, a, c, ka, kc), m, u_list, unit=unit, lead=lead, side_scale=(ka, kc),
                    h_off=float(kw.get("h_off", 0.0)))
    # step classes: LAT3 (cross-laser beat) unless LAT2's contexts are cheaper on this frame (2 of 20 dev frames, many
    # gaps); the magic tells the decoder which - no extra bits. nuScenes: firing units, no beat - LAT2 only
    a0 = start_units(st.codes[0])
    trial2, trial3 = Enc(), Enc()
    cd = Enc()
    use_prev = False
    if unit is not None:                       # nuScenes: the return mask with the vertical edges (HB-152)
        f0m = mask_offsets(st.th0, st.unit)
        if prev_masks is not None:             # HB-208: + the temporal edges (LATM) where cheaper - the encoder's
            tn, tm = Enc(), Enc()              # choice, as LAT2 / LAT3 (the magic tells; no extra bits)
            code_steps_mask(tn, u_list, counts, f0m)
            code_steps_mask(tm, u_list, counts, f0m, prev_masks)
            use_prev = tm.bits["steps"] < tn.bits["steps"]
        code_steps_mask(cd, u_list, counts, f0m, prev_masks if use_prev else None)
        lat3 = False
    else:
        code_steps(trial2, u_list, counts)
        code_steps_xl(trial3, u_list, counts, a0)
        lat3 = trial3.bits["steps"] < trial2.bits["steps"]
        if lat3:
            code_steps_xl(cd, u_list, counts, a0)
        else:
            code_steps(cd, u_list, counts)
    stats: dict = {"progress": "enc", **stats_units}
    if os.environ.get("PCC_RAY_DEBUG"):
        stats["debug"] = []
    ray = None
    if ray_tau is not None:                    # (tau, cell width, lateral steps h / v) as float32 side information
        lv = ray_lat if ray_lat_v is None else ray_lat_v
        wc = 2.0 * math.sqrt(ray_tau ** 2 - (ray_lat / 2.0) ** 2 - (lv / 2.0) ** 2)
        ray = tuple(float(np.float32(v)) for v in (ray_tau, wc, ray_lat, lv))
    pose_b = b""
    if kw.get("temporal"):                     # inter (HB-119): the previous scan at this posQ and the relative pose
        assert "pp" in b and "T" in b, "inter: the batch needs the previous scan (pp) and the relative pose (T)"
        assert not kw.get("temporal_render"), "inter codec: the raw previous points only"
        pose_b, Tq = pose_side(b["T"].numpy()[0])
        pp = b["pp"].numpy()
        pv = np.round((pp * 1000.0 + OFF_MM) / posq).astype(np.int64) if len(pp) else np.zeros((0, 3), dtype=np.int64)
        st.prev_pre = prev_scan_state(st, pv, Tq, dedup=bool(kw.get("prev_dedup")))
        st.tq = np.asarray(Tq, dtype=np.float64)[:3, 3].copy()      # HB-210: the relative motion (temporal_motion)
    if kw.get("head_offsets"):                 # HB-175: the chain heads' azimuth offsets, after the steps
        heads = head_index(st, int(kw.get("sectors", 0) or 0))
        Dh = head_steps(st, heads, float(kw["head_offsets"]), bool(kw.get("head_ground")))
        kv = np.round(head_true_offsets(st, heads, [p[ix] for ix in idx]) / Dh).astype(np.int64)
        code_head_offsets(cd, st, heads, kv)
        set_head_offsets(st, heads, kv, Dh)
        stats["heads"] = len(heads)
    code_geometry(cd, model, kw, st, [p[ix] for ix in idx], stats, fb, free=free, device=device, tol=tol, ray=ray)
    payload = cd.finish()
    if ray is None:
        head = header_bytes(st, (b"LATM" if use_prev else b"LATN") if unit is not None
                            else (b"LAT3" if lat3 else b"LAT2"), table=hdr_table_id(kw.get("hdr_table")))
    else:                                      # LATR: flags (bit 0: nuScenes - unit and return masks; bit 1: LAT3;
        flags = (1 if unit is not None else 0) | (2 if lat3 else 0)       # bit 2 / 3: firing offsets, 4 / 8 bits)
        extra = b""
        if unit is not None and "first" in b:  # nuScenes: the file order needs each laser's first firing (ANA-0021)
            f0 = mask_offsets(st.th0, st.unit)
            fk = np.array([int(b["first"].numpy()[ix[0]]) if len(ix) else int(f0[k]) for k, ix in enumerate(idx)])
            corr = fk - f0
            if np.all((corr >= -8) & (corr <= 7)):
                flags |= 4
                nib = (corr & 15).astype(np.uint8)
                nib = np.concatenate([nib, np.zeros(len(nib) % 2, dtype=np.uint8)])
                extra = (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8).tobytes()
            else:
                assert np.all((corr >= -128) & (corr <= 127)), "firing offset beyond int8"
                flags |= 8
                extra = corr.astype(np.int8).tobytes()
        head = header_bytes(st, b"LATR" + struct.pack("<B", flags)) + struct.pack("<ffff", *ray) + extra
    head = head + pose_b                       # inter: 6 float32 after the header (the model says whether)
    stream = head + struct.pack("<I", len(payload)) + payload
    if unit is not None:                       # HB-208: the next sweep's prev_masks (as its decoder returns them)
        stats["masks"] = dict(f0=mask_offsets(st.th0, st.unit), u=u_list)
    stats.update(bytes=len(stream), header_bytes=len(head) + 4, payload_bytes=len(payload), n=len(p), lat3=lat3, latm=use_prev,
                 steps_lat2_bits=trial2.bits.get("steps"), steps_lat3_bits=trial3.bits.get("steps"),
                 est_bits=dict(cd.bits), enc_s=time.perf_counter() - t0)
    return stream, stats


def decode(model, kw: dict, stream: bytes, fb=None, lead: int | None = None, device=None,
           prev_vox: np.ndarray | None = None, prev_masks: dict | None = None) -> tuple[np.ndarray, dict]:
    """-> decoded voxels (N, 3) int64 in coding order (laser by laser), statistics; LATR (ray mode): the decoded
    positions (N, 3) float64 in metres instead. LATN / LATM: stats["masks"] = dict(f0, u), the next sweep's
    prev_masks; LATM (HB-208) needs the previous sweep's (prev_masks, as the encoder had them)."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    assert stream[:4] in (b"LAT2", b"LAT3", b"LATN", b"LATR", b"LATM")
    latm = stream[:4] == b"LATM"
    assert not latm or prev_masks is not None, "LATM (HB-208): the previous sweep's masks are needed"
    latr = stream[:4] == b"LATR"
    h0 = 4
    if latr:
        flags = stream[4]
        h0 = 5
        lat3, latn = bool(flags & 2), bool(flags & 1)
    else:
        lat3 = stream[:4] == b"LAT3"
        latn = stream[:4] in (b"LATN", b"LATM")
    posq, K = struct.unpack_from("<HB", stream, h0)
    off = h0 + 3
    if K & 0x80:                               # HB-194: the compact header (table id, then the field bits)
        K &= 0x7F
        tid = stream[off]
        counts, arrs, off = read_compact_side(stream, off + 1, K, tid)
    else:
        counts = list(struct.unpack_from(f"<{K}H", stream, off))
        off += 2 * K
        arrs = []
        for _ in range(3):
            arrs.append(np.frombuffer(stream, dtype="<i2", count=K, offset=off).astype(np.int16))
            off += 2 * K
    (sc_,) = struct.unpack_from("<B", stream, off)                  # the cone codes' scale (side_scales)
    off += 1
    m = np.frombuffer(stream, dtype=np.float32, count=6, offset=off).astype(np.float64)
    off += 24
    unit = None
    if latn:
        (unit,) = struct.unpack_from("<f", stream, off)
        off += 4
    ray = None
    corr = None
    if latr:
        ray = tuple(float(v) for v in struct.unpack_from("<ffff", stream, off))
        off += 16
        if flags & 4:
            nb = (K + 1) // 2
            raw = np.frombuffer(stream, dtype=np.uint8, count=nb, offset=off)
            nib = np.stack([raw & 15, raw >> 4], 1).reshape(-1)[:K].astype(np.int64)
            corr = np.where(nib >= 8, nib - 16, nib)
            off += nb
        elif flags & 8:
            corr = np.frombuffer(stream, dtype=np.int8, count=K, offset=off).astype(np.int64)
            off += K
    Tq = None
    if kw.get("temporal"):                     # inter (HB-119): the relative pose after the header
        Tq = pose_from_side(np.frombuffer(stream, dtype=np.float32, count=6, offset=off))
        off += 24
    (n_pay,) = struct.unpack_from("<I", stream, off)
    off += 4
    cd = Dec(stream[off:off + n_pay])
    masks_out = None
    if latn:                                   # the return mask; th0 / unit as the encoder dequantised them
        th0d = np.asarray(arrs[0], dtype=np.int16).astype(np.float64) * Q_TH0
        f0m = mask_offsets(th0d, float(np.float32(unit)))
        u_list = code_steps_mask(cd, None, counts, f0m, prev_masks if latm else None)
        masks_out = dict(f0=f0m, u=u_list)
    else:
        u_list = code_steps_xl(cd, None, counts, start_units(arrs[0])) if lat3 else code_steps(cd, None, counts)
    st = FrameState(posq, counts, arrs[0], arrs[1], arrs[2], m, u_list, unit=unit, lead=lead, side_scale=(sc_ & 15, sc_ >> 4),
                    h_off=float(kw.get("h_off", 0.0)))
    if kw.get("head_offsets"):                 # HB-175: the chain heads' azimuth offsets, after the steps
        heads = head_index(st, int(kw.get("sectors", 0) or 0))
        set_head_offsets(st, heads, code_head_offsets(cd, st, heads, None),
                         head_steps(st, heads, float(kw["head_offsets"]), bool(kw.get("head_ground"))))
    if Tq is not None:                         # the previous scan as the caller decoded it (None: the first scan)
        st.prev_pre = prev_scan_state(st, prev_vox, Tq, dedup=bool(kw.get("prev_dedup")))
        st.tq = np.asarray(Tq, dtype=np.float64)[:3, 3].copy()      # HB-210: the relative motion (temporal_motion)
    stats: dict = {"progress": "dec"}
    if masks_out is not None:
        stats["masks"] = masks_out
    code_geometry(cd, model, kw, st, None, stats, fb, device=device, ray=ray)
    if latr:
        vox = st.pf_flat.copy()                # laser by laser, as st.vt
        if corr is not None:                   # nuScenes: the file's order and frame (firing-major, ring-minor, y back)
            th0d = np.asarray(arrs[0], dtype=np.int16).astype(np.float64) * Q_TH0
            f0 = mask_offsets(th0d, float(np.float32(unit)))
            firing = np.concatenate([f0[k] + corr[k] + np.asarray(u_list[k], dtype=np.int64) for k in range(K)])
            from pcc.data.nuscenes import N_RINGS
            ring = np.concatenate([np.full(counts[k], N_RINGS - 1 - k, dtype=np.int64) for k in range(K)])
            order = np.lexsort((ring, firing))
            vox = vox[order]
            vox[:, 1] = -vox[:, 1]
            stats["file_order"] = True
    else:
        vox = np.concatenate([st.vt[k] for k in range(K)])
    stats["dec_s"] = time.perf_counter() - t0
    stats["side"] = dict(K=K, n=st.n.copy(), th0=st.th0.copy(), a=st.a.copy(), c=st.c.copy(), m=st.m.copy())   # HB-199
    stats["T"] = Tq                            # the relative pose as decoded (inter; None intra) - 2026-12-21, ANA-0026
    return vox, stats
