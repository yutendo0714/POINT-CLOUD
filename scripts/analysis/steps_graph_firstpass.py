"""First pass of HB-137 (2026-12-09): code the lattice's sampling pattern (which 0.09-deg units of each laser returned,
the "step classes" of the lattice coder, ~0.385 bpp in LAT2 = ~11% of the posQ 64 total) with the acquisition graph:
the lasers above are decoded first, so the occupancy of the upper lasers at the same azimuth is a free context.

Ideal adaptive code lengths (-log2 of count-based probabilities, counts updated as the coder would) per frame, bits per
input point. Variants:
  lat2   : the LAT2 step coder (symbol min(n, 16) - 1 per return, context = (units since the last odd step,
           previous odd-step interval)); escapes as code_uint (4 bits per hex digit + 4).
  bin_own: binary map over units (1 = a return), context = own history only (units since the last return, since the
           last odd step, period) - the graph-free control of the binary form.
  bin_up : bin_own + the upper laser's occupancy at the aligned azimuth (3 bits: aligned unit -1, 0, +1).
  bin_up2: bin_up + the laser two above at the aligned unit (1 bit) + whether the upper laser is in a gap (>= 3 units).
  bin_upr: bin_up + the upper laser's return range class at the aligned unit (near / mid / far / none) - geometry is
           decoded after the steps in LAT2, so this one needs the order "steps of laser k after geometry of k - 1".
  pll    : the LAT2 symbol with a phase-locked context: the 1-unit steps of a laser come every ~11.7 units (a beat of
           the firing period against the 0.09-deg grid, intervals 11 / 13 in a Sturmian pattern); a line fit to the last
           W odd-step positions predicts the next one, context = (2 x (predicted - current position), clipped).
  pll_up : pll + whether the laser above is in a gap (no return within +-2 units) at the aligned azimuth (graph).
  xl     : cross-laser beat (graph): laser k's odd events aligned with the laser above's (same 11 / 13 sequence up to
           an offset); context = (upper's next event + offset - current position, match quality).
  xl_up  : xl + the upper gap flag.
Breakdown: the share of lat2 bits in gaps (n >= 3) vs the beat (n in {1, 2}).

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/analysis/steps_graph_firstpass.py --stride 40 --frames 50
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.context import UNIT  # noqa: E402
from pcc.lattice.data import CACHE, frame_inputs  # noqa: E402

TURN = int(round(2 * math.pi / UNIT))       # 4000 units per turn


def lasers(path: str):
    seq, i = Path(path).parts[-3], int(Path(path).stem)
    z = np.load(CACHE / f"{seq}.npz")
    d = frame_inputs(path, z["m"][i], z["a"][i], z["c"][i])
    K = 64
    out = []
    r = np.linalg.norm(d["p"], axis=1)
    for k in range(K):
        sel = np.where(d["laser"] == k)[0]
        if len(sel) == 0:
            out.append(None)
            continue
        out.append(dict(u=d["u"][sel].astype(np.int64), th0=float(d["th0"][sel[0]]), r=r[sel]))
    return out, len(d["p"])


class Adaptive:
    """Count-based adaptive model per context (counts start at 1, +24 per symbol, halved above 60000 - as LAT2)."""

    def __init__(self, n_sym: int):
        self.n_sym = n_sym
        self.t: dict = {}

    def bits(self, ctx, s: int) -> float:
        c = self.t.get(ctx)
        if c is None:
            c = self.t[ctx] = np.ones(self.n_sym, dtype=np.int64)
        b = -math.log2(c[s] / c.sum())
        c[s] += 24
        if c.sum() > 60000:
            np.maximum(c // 2, 1, out=c)
        return b


def uint_bits(v: int) -> float:
    nd = max(1, math.ceil(math.log2(v + 1) / 4))
    return 4.0 + 4.0 * nd


def lat2_bits(L) -> tuple[float, float, float]:
    """(total, bits on n in {1, 2}, bits on n >= 3)."""
    m = Adaptive(16)
    tot = beat = gap = 0.0
    for lz in L:
        if lz is None:
            continue
        u = lz["u"]
        since, period, pos, last_odd = 0, 0, 0, None
        for j in range(1, len(u)):
            n = int(u[j] - u[j - 1])
            s = min(n, 16) - 1
            b = m.bits((min(since, 15), period), s)
            if s == 15:
                b += uint_bits(n - 16)
            tot += b
            if n <= 2:
                beat += b
            else:
                gap += b
            pos += n
            if n % 2 == 1:
                if last_odd is not None:
                    period = min(pos - last_odd, 15)
                last_odd, since = pos, 0
            else:
                since += n
    return tot, beat, gap


def occ_map(lz) -> tuple[np.ndarray, np.ndarray]:
    """Occupancy over absolute azimuth units (0..TURN-1, from the laser's start azimuth) and range class per unit."""
    occ = np.zeros(TURN + 8, dtype=np.int8)
    rc = np.zeros(TURN + 8, dtype=np.int8)
    a0 = int(round(lz["th0"] / UNIT))
    idx = np.mod(a0 + lz["u"], TURN)
    occ[idx] = 1
    rc[idx] = 1 + np.digitize(lz["r"], [8.0, 25.0])
    return occ, rc


def bin_bits(L, variant: str) -> float:
    m = Adaptive(2)
    maps = [None if lz is None else occ_map(lz) for lz in L]
    tot = 0.0
    for k, lz in enumerate(L):
        if lz is None:
            continue
        u = lz["u"]
        a0 = int(round(lz["th0"] / UNIT))
        up = maps[k - 1] if k >= 1 else None
        up2 = maps[k - 2] if k >= 2 else None
        uset = np.zeros(int(u[-1]) + 1, dtype=np.int8)
        uset[u] = 1
        since_ret, since_odd, period, pos, last_odd = 0, 0, 0, 0, None
        for t in range(1, int(u[-1]) + 1):
            since_ret += 1
            own = (min(since_ret, 4), min(since_odd + since_ret, 15), period)
            ctx = own
            if variant != "bin_own":
                if up is None:
                    upc = (9,)
                else:
                    g = (a0 + t) % TURN
                    o = up[0]
                    upc = (int(o[g - 1]), int(o[g]), int(o[(g + 1) % TURN]))
                    if variant == "bin_up2":
                        gap = int(o[(g - 2) % TURN] + o[g - 1] + o[g] + o[(g + 1) % TURN] + o[(g + 2) % TURN] == 0)
                        upc = upc + (9 if up2 is None else int(up2[0][g]), gap)
                    elif variant == "bin_upr":
                        upc = upc + (int(max(up[1][g - 1], up[1][g], up[1][(g + 1) % TURN])),)
                ctx = own + upc
            bit = int(uset[t])
            tot += m.bits(ctx, bit)
            if bit:
                n = since_ret
                pos += n
                if n % 2 == 1:
                    if last_odd is not None:
                        period = min(pos - last_odd, 15)
                    last_odd, since_odd = pos, 0
                else:
                    since_odd += n
                since_ret = 0
    return tot


def pll_bits(L, variant: str, W: int = 6) -> tuple[float, float, float]:
    m = Adaptive(16)
    maps = [None if lz is None else occ_map(lz)[0] for lz in L]
    tot = beat = gap = 0.0
    P_glob = 11.7
    for k, lz in enumerate(L):
        if lz is None:
            continue
        u = lz["u"]
        a0 = int(round(lz["th0"] / UNIT))
        odd_pos: list[int] = []
        for j in range(1, len(u)):
            pos = int(u[j - 1])
            if len(odd_pos) >= 3:
                q = np.asarray(odd_pos[-W:], dtype=np.float64)
                if len(q) >= 3:
                    mi = np.arange(len(q), dtype=np.float64)
                    P = (q[-1] - q[0]) / (len(q) - 1)
                    P = P if 8.0 < P < 16.0 else P_glob
                    cfit = (q - mi * P).mean()
                    pred = cfit + len(q) * P
                    ph = 0 if pred < pos + 0.5 else int(np.clip(round(2 * (pred - pos)), 1, 30))   # 0 = overdue
                else:
                    ph = 31
            else:
                ph = 31
            ctx = (ph,)
            if variant in ("pll_up", "pll_up2"):
                g = (a0 + pos + 2) % TURN
                for dk in ((1,) if variant == "pll_up" else (1, 2)):
                    o = maps[k - dk] if k >= dk else None
                    if o is None:
                        ctx = ctx + (2,)
                    else:
                        ctx = ctx + (int(o[(g - 2) % TURN] + o[(g - 1) % TURN] + o[g] + o[(g + 1) % TURN]
                                         + o[(g + 2) % TURN] == 0),)
            n = int(u[j] - u[j - 1])
            s_ = min(n, 16) - 1
            b = m.bits(ctx, s_)
            if s_ == 15:
                b += uint_bits(n - 16)
            tot += b
            if n <= 2:
                beat += b
            else:
                gap += b
            if n % 2 == 1:
                odd_pos.append(int(u[j]) if n == 1 else int(u[j - 1]) + 1)
                if len(odd_pos) >= 2 and 8 <= odd_pos[-1] - odd_pos[-2] <= 16:
                    P_glob = 0.99 * P_glob + 0.01 * (odd_pos[-1] - odd_pos[-2])
    return tot, beat, gap


def odd_events(u: np.ndarray) -> np.ndarray:
    """Positions (units from the laser's start) of the odd steps: the 1-unit step's end, or 1 unit into an odd gap."""
    d = np.diff(u)
    pos = np.where(d == 1, u[1:], u[:-1] + 1)
    return pos[d % 2 == 1]


class Aligner:
    """Tracks the offset between a laser's odd events and a reference laser's (decoded first)."""

    def __init__(self, E: np.ndarray, W: int = 24):
        self.E, self.W = E, W
        self.dlt, self.pred, self.hits = None, None, []

    def score(self, recent: np.ndarray, dlt: int) -> int:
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
        recent = np.asarray(A[-self.W:])
        E = self.E
        lo, hi = np.searchsorted(E, ev - 80), np.searchsorted(E, ev + 81)
        best_d, best_s = None, -1
        for dlt in sorted({ev - int(e) for e in E[lo:hi]}, key=abs):
            sc = self.score(recent, dlt)
            if sc > best_s:
                best_d, best_s = dlt, sc
        if self.dlt is not None and self.score(recent, self.dlt) >= best_s - 1:
            best_d = self.dlt
        self.dlt = best_d
        if best_d is not None:
            nx = np.searchsorted(E, ev - best_d + 0.5)
            self.pred = int(E[nx]) + best_d if nx < len(E) else None

    def conf(self) -> int:
        return sum(self.hits[-4:])


def xl_bits(L, variant: str, W: int = 24) -> tuple[float, float, float]:
    """Cross-laser beat: the 11 / 13-unit interval sequence of the odd steps is the same on every laser (one rotor and
    firing clock) up to an offset that stays constant over long stretches (2026-12-09: lasers 49 -> 50 at -42
    units, exact on 7 of 10 sweep windows). Align laser k's last W odd events with the events of a laser decoded
    earlier: the offset with the most exact matches (kept unless another is better by 2), the next event predicted =
    the reference's next event + offset. Context = (predicted - current position, clipped; hits of the last 4
    predictions); with fewer than 2 hits, the LAT2 context instead (since the last odd step, period).
    xl: the laser above only. xl6: the reference among the 6 lasers above with the most hits in its last 8
    predictions (an edge of the acquisition graph chosen by the decoded data). xl_up: xl6 + the upper gap flag."""
    m = Adaptive(16)
    maps = [None if lz is None else occ_map(lz)[0] for lz in L]
    evs = [None if lz is None else int(round(lz["th0"] / UNIT)) + odd_events(lz["u"]) for lz in L]
    tot = beat = gap = 0.0
    R = 1 if variant == "xl" else 6
    for k, lz in enumerate(L):
        if lz is None:
            continue
        u = lz["u"]
        a0 = int(round(lz["th0"] / UNIT))
        als = [Aligner(evs[k - r], W) for r in range(1, R + 1)
               if k - r >= 0 and evs[k - r] is not None and len(evs[k - r]) > 3]
        A: list[int] = []
        since, period, upos, last_odd = 0, 0, 0, None
        for j in range(1, len(u)):
            pos = a0 + int(u[j - 1])
            best = None
            for al in als:
                if al.pred is not None:
                    key = (sum(al.hits[-8:]), al.conf())
                    if best is None or key > best[0]:
                        best = (key, al)
            if best is not None and best[1].conf() >= 2:
                ctx = ("x", int(np.clip(best[1].pred - pos, -2, 20)), best[1].conf())
            else:
                ctx = ("l", min(since, 15), period)
            if variant == "xl_up":
                g = (pos + 2) % TURN
                o = maps[k - 1] if k >= 1 else None
                ctx = ctx + ((2,) if o is None else (int(o[(g - 2) % TURN] + o[(g - 1) % TURN] + o[g] + o[(g + 1) % TURN]
                                                         + o[(g + 2) % TURN] == 0),))
            n = int(u[j] - u[j - 1])
            s_ = min(n, 16) - 1
            b = m.bits(ctx, s_)
            if s_ == 15:
                b += uint_bits(n - 16)
            tot += b
            if n <= 2:
                beat += b
            else:
                gap += b
            upos += n
            if n % 2 == 1:
                if last_odd is not None:
                    period = min(upos - last_odd, 15)
                last_odd, since = upos, 0
                A.append(a0 + (int(u[j]) if n == 1 else int(u[j - 1]) + 1))
                for al in als:
                    al.update(A)
            else:
                since += n
    return tot, beat, gap


def job(path: str):
    L, n = lasers(path)
    t, beat, gap = lat2_bits(L)
    K = len(L)
    hdr = 4 + 3 + 2 * K + 3 * 2 * K + 24 + 4          # LAT2 header bytes (codec.header_bytes + payload length)
    row = dict(file=path, n=n, lat2=t / n, lat2_beat=beat / n, lat2_gap=gap / n, header_bpp=8.0 * hdr / n)
    for v in ARGS_PLL:
        t, beat, gap = pll_bits(L, v)
        row.update({v: t / n, v + "_beat": beat / n, v + "_gap": gap / n})
    for v in ARGS_XL:
        t, beat, gap = xl_bits(L, v)
        row.update({v: t / n, v + "_beat": beat / n, v + "_gap": gap / n})
    for v in ARGS_BIN:
        row[v] = bin_bits(L, v) / n
    return row


ARGS_BIN: tuple = ()
ARGS_PLL: tuple = ()
ARGS_XL: tuple = ("xl", "xl6", "xl_up")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--stride", type=int, default=40)
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="outputs/runs/ANA-steps-graph/firstpass.json")
    ap.add_argument("--bin", action="store_true", help="also the binary-map variants (slow; diluted contexts)")
    ap.add_argument("--pll", action="store_true", help="also the own-laser phase-locked variants (worse: 0.533 bpp)")
    ap.add_argument("--xl", nargs="*", default=["xl", "xl6", "xl_up"], help="cross-laser variants to run")
    ap.add_argument("--seqs", nargs="*", default=None, help="several sequences (overrides --seq), e.g. 11 12 ... 21")
    ap.add_argument("--root", default="data/semantickitti",
                    help="dataset root with sequences/<seq>/velodyne (data/kitti360_seq: KITTI-360, ADR-0018)")
    args = ap.parse_args()
    global ARGS_BIN, ARGS_PLL, ARGS_XL
    ARGS_XL = tuple(args.xl)
    if args.pll:
        ARGS_PLL = ("pll", "pll_up")
    if args.bin:
        ARGS_BIN = ("bin_own", "bin_up", "bin_up2", "bin_upr")
    seqs = args.seqs if args.seqs else [args.seq]
    files = []
    for sq in seqs:
        files += [str(f) for f in sorted((ROOT / args.root / "sequences" / sq / "velodyne").glob("*.bin"))
                  [:: args.stride][: args.frames]]
    with Pool(args.workers) as pool:
        rows = pool.map(job, files)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    keys = [k for k in rows[0] if k not in ("file", "n")]
    for k in keys:
        print(f"{k:10s} {np.mean([r[k] for r in rows]):.4f} bpp")


if __name__ == "__main__":
    main()
