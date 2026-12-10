"""First pass of HB-149 (2026-12-10): can the decoded geometry predict the missing returns (step gaps)?

The step classes (which 0.09-deg units returned; 0.36-0.43 bpp, 5-20% of the lattice's total) are coded before the
geometry, with adaptive counts on the beat (LAT3, ANA-0018). Gaps (steps of 3 units or more: ~2% of the steps) take
~40% of the step bits. They come from the scene - sky, ranges past the sensor's reach, absorbing surfaces - so the
geometry decoded so far (the laser above at the same azimuth, this laser's last returns) should predict them. A
learned step model interleaved with the geometry (the wavefront has the lasers above decoded past this azimuth) could
use that; the current coder cannot.

Plug-in conditional entropies of the step (class min(n, 8)) per return, on dev frames, under nested contexts:
  A: the previous step of this laser + the laser group (what a count model like LAT2 sees, without the beat phase)
  B: A + the laser above: gap / no return / its range bucket at this azimuth (decoded before this laser)
  C: B + this laser's previous return range bucket
Reported in bits per point (all returns), split into "gap" steps and regular ones.

  nice -n 19 python scripts/analysis/gap_firstpass.py --n 20
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from pcc.lattice.context import UNIT
from pcc.lattice.data import sensor_for
from pcc.lattice.sensor import read_lattice, tproxy, undo_motion

REPO = Path(__file__).resolve().parents[2]


def laser_steps(path: str):
    s = sensor_for(path)
    xyz, laser = read_lattice(path)
    q = undo_motion(s["m"], xyz, tproxy(np.arctan2(xyz[:, 1], xyz[:, 0])))
    th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
    rho = np.hypot(q[:, 0], q[:, 1])
    out = {}
    for k in np.unique(laser):
        idx = np.where(laser == k)[0]
        if len(idx) < 50:
            continue
        tk = np.unwrap(th[idx])
        n = np.maximum(np.round(np.diff(tk) / UNIT), 1).astype(np.int64)
        u = np.r_[0, np.cumsum(n)]
        az = np.mod(tk, 2 * np.pi)                                     # azimuth of each return
        out[int(k)] = dict(n=n, u=u, az=az, rho=rho[idx])
    return out


def cond_bits(y: np.ndarray, ctx: np.ndarray) -> float:
    """Plug-in sum of -log2 p(y | ctx) with add-0.5 smoothing (y small integers)."""
    ky = y.max() + 1
    key = ctx * ky + y
    _, inv_c = np.unique(ctx, return_inverse=True)
    cnt_cy = {}
    uk, ck = np.unique(key, return_counts=True)
    tot = np.bincount(inv_c)
    # p(y | c) = (count(c, y) + 0.5) / (count(c) + 0.5 ky)
    lut = dict(zip(uk.tolist(), ck.tolist()))
    num = np.array([lut[k] for k in key.tolist()], dtype=float) + 0.5
    den = tot[inv_c].astype(float) + 0.5 * ky
    return float(-np.log2(num / den).sum())


def rbucket(r: np.ndarray) -> np.ndarray:
    return np.digitize(r, [5.0, 10.0, 20.0, 40.0, 60.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--stride", type=int, default=200)
    args = ap.parse_args()
    files = sorted((REPO / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))[
        args.stride // 2:: args.stride][: args.n]
    Y, CA, CB, CC, npts = [], [], [], [], 0
    for f in files:
        L = laser_steps(str(f))
        npts += sum(len(v["u"]) for v in L.values())
        for k, v in L.items():
            n = v["n"]
            y = np.minimum(n, 8)
            prev = np.r_[2, y[:-1]]
            grp = 0 if k < 16 else (1 if k < 40 else 2)
            # the laser above (k - 1) at this return's azimuth: is the azimuth inside one of its gaps? its range there
            up = L.get(k - 1)
            az_t = v["az"][1:]
            if up is not None:
                order = np.argsort(up["az"])
                a_s, r_s = up["az"][order], up["rho"][order]
                j = np.searchsorted(a_s, az_t).clip(1, len(a_s) - 1)
                jn = np.where(np.abs(a_s[j] - az_t) < np.abs(a_s[j - 1] - az_t), j, j - 1)
                d = np.abs(a_s[jn] - az_t)
                d = np.minimum(d, 2 * np.pi - d)
                up_state = np.where(d > 2.5 * UNIT, 6, rbucket(r_s[jn]))  # 6: no return of the laser above near here
            else:
                up_state = np.full(len(az_t), 7)
            rb = rbucket(v["rho"][:-1])                                  # this laser's previous return
            Y.append(y)
            CA.append(prev * 3 + grp)
            CB.append((prev * 3 + grp) * 8 + up_state)
            CC.append(((prev * 3 + grp) * 8 + up_state) * 6 + rb)
    y = np.concatenate(Y)
    gap = y >= 3
    out = {}
    for name, C in (("A", CA), ("B", CB), ("C", CC)):
        c = np.concatenate(C).astype(np.int64)
        tot = cond_bits(y, c)
        g = cond_bits(y[gap], c[gap]) if False else None
        out[name] = tot
        print(f"context {name}: {tot / npts:.4f} bits per point (steps of all returns)")
    print(f"{len(files)} frames, {npts} points, gaps {gap.mean() * 100:.2f}% of the steps")
    print(f"B vs A: {100 * (out['B'] / out['A'] - 1):+.1f}%, C vs A: {100 * (out['C'] / out['A'] - 1):+.1f}%")


if __name__ == "__main__":
    main()
