"""HB-152 follow-up (2026-12-12): richer contexts for nuScenes' return masks (the step classes of the LATN / LATR streams,
0.40 bpp of the ray mode's 3.13). The real coder's context is (own previous 2 bits, the laser above's bit at the same
and the next firing, laser group); here: the ideal adaptive code length (KT estimator per context, symbols in coding
order) of several context sets on the same masks, every 60th val keyframe.

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/analysis/mask_context_firstpass.py --stride 60
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import nuscenes  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.data_nuscenes import NuScenesLatticeFrames  # noqa: E402


def masks_of(d: dict):
    """Per laser: (f0 as the coder aligns it, the mask bits from the first scene return to the last)."""
    laser = np.asarray(d["laser"])
    u = np.asarray(d["u"]).astype(np.int64)
    th0 = np.asarray(d["th0"])
    unit = float(np.float32(np.asarray(d["unit"])[0]))
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    th0k = np.array([th0[ix[0]] if len(ix) else 0.0 for ix in idx])
    th0q = codec.quant_side(th0k, th0k * 0, th0k * 0)[0].astype(np.float64) * codec.Q_TH0
    f0 = codec.mask_offsets(th0q, unit)
    out = []
    for k in range(K):
        if len(idx[k]) == 0:
            out.append(None)
            continue
        uk = u[idx[k]]
        bits = np.zeros(int(uk[-1]) + 1, dtype=np.int64)
        bits[uk] = 1
        out.append((int(f0[k]), bits))
    return out


def ctx_features(masks, k: int, j: int, bits: np.ndarray):
    """Candidate context features for bit j of laser k (bits[:j] decoded; lasers above decoded entirely)."""
    p1 = int(bits[j - 1]) if j >= 1 else 1
    p2 = int(bits[j - 2]) if j >= 2 else 1
    p3 = int(bits[j - 3]) if j >= 3 else 1
    run = 0                                            # length of the current run of p1's value (capped)
    while run < 8 and j - 1 - run >= 0 and bits[j - 1 - run] == p1:
        run += 1

    def above(o: int, dj: int):
        if k - o < 0 or masks[k - o] is None:
            return 2
        f0u, bu = masks[k - o]
        f0k = masks[k][0]
        ix = f0k + j + dj - f0u
        return int(bu[ix]) if 0 <= ix < len(bu) else 2

    return dict(p1=p1, p2=p2, p3=p3, run=min(run, 4), u0=above(1, 0), u1=above(1, 1), um=above(1, -1),
                u2=above(1, 2), v0=above(2, 0), v1=above(2, 1), grp=min(k // 8, 3))


SETS = {
    "coder (p1 p2 u0 u1 grp)": ("p1", "p2", "u0", "u1", "grp"),
    "+ p3": ("p1", "p2", "p3", "u0", "u1", "grp"),
    "+ um (above, previous firing)": ("p1", "p2", "u0", "u1", "um", "grp"),
    "+ v0 v1 (two above)": ("p1", "p2", "u0", "u1", "v0", "v1", "grp"),
    "+ run": ("p1", "p2", "u0", "u1", "run", "grp"),
    "+ u2": ("p1", "p2", "u0", "u1", "u2", "grp"),
    "+ um v0": ("p1", "p2", "u0", "u1", "um", "v0", "grp"),
    "+ um v0 run": ("p1", "p2", "u0", "u1", "um", "v0", "run", "grp"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=60)
    a = ap.parse_args()
    files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, a.stride)
    total = {name: 0.0 for name in SETS}
    npts = 0
    for fi, f in enumerate(files):
        d = NuScenesLatticeFrames([f])[0]
        masks = masks_of(d)
        npts += len(np.asarray(d["laser"]))
        counts = {name: defaultdict(lambda: [0.5, 0.5]) for name in SETS}   # KT per frame (the coder restarts)
        for k, m in enumerate(masks):
            if m is None:
                continue
            bits = m[1]
            for j in range(1, len(bits)):
                feat = ctx_features(masks, k, j, bits)
                s = int(bits[j])
                for name, keys in SETS.items():
                    c = counts[name][tuple(feat[x] for x in keys)]
                    total[name] -= math.log2(c[s] / (c[0] + c[1]))
                    c[s] += 1
        if fi % 10 == 0:
            print(fi, {n: round(v / npts, 4) for n, v in total.items()}, flush=True)
    base = total["coder (p1 p2 u0 u1 grp)"]
    print(f"{len(files)} frames, {npts} points")
    for name, v in total.items():
        print(f"{name:34s} {v / npts:.4f} bpp ({100 * (v / base - 1):+.1f}%)")


if __name__ == "__main__":
    main()
