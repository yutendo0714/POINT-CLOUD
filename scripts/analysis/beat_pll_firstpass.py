"""HB-172 first pass (2026-12-18): the step classes' beat predicted by a phase tracker along each laser's chain.

The step classes (side information, ~0.38-0.43 bpp on KITTI) say which 0.09-deg grid slots returned. The true azimuths
sit on that grid (steps of 1 and 2 units) and a laser fires about every P = 1.845 units, so between two consecutive
firings the step is 2 units, and 1 unit where the firing positions cross a grid half-unit (the beat); a missed firing
adds about P. Coding only the firing structure costs ~0.17 bpp; the beat (1 vs 2) ~0.21 bpp (HB-138).

If the firing period is steady, the beat is a rounding pattern: u_j = round(a + P f_j) with f_j the firing index and a
the laser's phase. A tracker that fits (a, P) to the laser's last W decoded returns (least squares of u on f) predicts
the next return's grid position for any firing gap, and the beat becomes nearly deterministic except where the
prediction sits near a half-unit. Here, per return (ideal adaptive code lengths, KT estimates):
  firings  the firing gap df = max(1, round(n / P)) (context: the previous gap, capped);
  beat     the step n given df, under three contexts:
             lat2-like: (units since the last 1-unit step, capped; df)
             tracker:   (df; the tracker's predicted step; the predicted position's distance to the half-unit, 6 bins)
             both
Compared with the codec's step coders (LAT2 / LAT3) on the same frames.

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/analysis/beat_pll_firstpass.py --n 10
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.data import LatticeFrames  # noqa: E402

P0 = 1.845


class KT:
    """Adaptive (KT) code lengths per context."""

    def __init__(self, n_sym: int):
        self.n = n_sym
        self.t: dict = {}
        self.bits = 0.0

    def code(self, ctx, s: int):
        c = self.t.setdefault(ctx, np.full(self.n, 0.5))
        self.bits += -math.log2(c[s] / c.sum())
        c[s] += 1


def laser_bits(u: np.ndarray, W: int, coders: dict):
    n = np.diff(u)
    if not len(n):
        return
    df = np.maximum(1, np.round(n / P0)).astype(np.int64)
    f = np.r_[0, np.cumsum(df)]
    prev_df = 1
    since_odd = 0
    for j in range(len(n)):
        # firing gap
        coders["firings"].code(min(prev_df, 3), int(min(df[j], 15)))
        # the tracker's prediction from the last W returns (u on f), before this step
        lo = max(0, j + 1 - W)
        ff, uu = f[lo:j + 1].astype(np.float64), u[lo:j + 1].astype(np.float64)
        if len(ff) >= 4 and ff[-1] > ff[0]:
            Pm, a = np.polyfit(ff, uu, 1)
        else:
            Pm, a = P0, uu[-1] - P0 * ff[-1]
        pos = a + Pm * f[j + 1]                          # predicted grid position of the next return
        pred_step = int(np.clip(np.round(pos) - u[j], 1, 15))
        dist = abs((pos - math.floor(pos)) - 0.5)        # 0 = on a half-unit (ambiguous), 0.5 = on a grid slot
        dbin = min(int(dist / 0.5 * 6), 5)
        # the step given the firing gap: relative to 2 * df - 1 (the beat), capped symbols
        base = 2 * int(df[j]) - 1
        s = int(np.clip(n[j] - base + 2, 0, 15))
        rel_pred = int(np.clip(pred_step - base + 2, 0, 15))
        coders["beat_lat2"].code((min(since_odd, 12), min(int(df[j]), 3)), s)
        coders["beat_tracker"].code((min(int(df[j]), 3), rel_pred, dbin), s)
        coders["beat_both"].code((min(since_odd, 12), min(int(df[j]), 3), rel_pred, dbin), s)
        since_odd = 0 if n[j] % 2 == 1 else since_odd + 1
        prev_df = int(df[j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--window", type=int, default=48)
    ap.add_argument("--out", default="outputs/runs/ANA-0024/beat_pll_firstpass.json")
    ap.add_argument("--h-off", type=float, default=0.0,
                    help="HB-192 (2026-12-19): units from the firing azimuths with the lasers' emitter offsets (m)")
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 400)][: a.n]
    coders = {k: KT(16) for k in ("firings", "beat_lat2", "beat_tracker", "beat_both")}
    lat2 = lat3 = 0.0
    N = 0
    for i, fpath in enumerate(files):
        d = LatticeFrames([fpath], h_off=a.h_off)[0]
        laser, u = d["laser"].numpy(), d["u"].numpy().astype(np.int64)
        th0 = d["th0"].numpy()
        K = int(laser.max()) + 1
        idx = [np.where(laser == k)[0] for k in range(K)]
        u_list = [u[ix] for ix in idx]
        counts = [len(ix) for ix in idx]
        th0k = np.array([th0[ix[0]] if len(ix) else 0.0 for ix in idx])
        e2, e3 = codec.Enc(), codec.Enc()
        codec.code_steps(e2, u_list, counts)
        codec.code_steps_xl(e3, u_list, counts, codec.start_units(codec.quant_side(th0k, np.zeros(K), np.zeros(K))[0]))
        lat2 += e2.bits["steps"]
        lat3 += e3.bits["steps"]
        for uu in u_list:
            laser_bits(uu, a.window, coders)
        N += len(u)
        print(f"[{i + 1}/{len(files)}] {Path(fpath).stem}", flush=True)
    res = {k: v.bits / N for k, v in coders.items()}
    res.update(lat2=lat2 / N, lat3=lat3 / N, n=N)
    print(f"\n{len(files)} frames of 08, {N} points (bits per point)")
    print(f"  codec step coders: LAT2 {res['lat2']:.4f}, LAT3 {res['lat3']:.4f}")
    print(f"  firing gaps {res['firings']:.4f} + beat: lat2-like context {res['beat_lat2']:.4f} (total "
          f"{res['firings'] + res['beat_lat2']:.4f}), tracker {res['beat_tracker']:.4f} (total "
          f"{res['firings'] + res['beat_tracker']:.4f}), both {res['beat_both']:.4f} (total "
          f"{res['firings'] + res['beat_both']:.4f})")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
