"""Is the slow drift of the firing lattice's phase (ANA-0010: 3-33 mrad over a sweep, "not shared between lasers")
shared within the HDL-64E's firing blocks (upper lasers 0-31, lower 32-63)? If so, a node whose own laser gives no
phase (near nodes wider than a unit, ANA-0014) could borrow it from the other lasers of its block.

Per laser: the lattice phase of every return (true sensor azimuth modulo the 0.09-deg unit, as an angle), its circular
mean in azimuth bins (5 deg); the drift = that curve minus its own mean. Reported: the circular correlation of the
drift curves between laser pairs - same block / other block / neighbouring lasers -, and how much of each laser's drift
the mean drift of its block explains.

  source env/activate.sh
  python scripts/analysis/phase_drift_sharing.py --frames 5 --stride 800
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
from pcc.lattice.sensor import read_lattice, tproxy, undo_motion  # noqa: E402

UNIT = math.radians(0.09)
CACHE = ROOT / "outputs" / "cache" / "kitti_sensor"


def frame(path, fi, sens, nbins):
    p, laser = read_lattice(path)
    m = sens["m"][fi]
    q = undo_motion(m, p, tproxy(np.arctan2(p[:, 1], p[:, 0])))
    az = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
    z = np.exp(1j * 2 * np.pi * az / UNIT)
    K = int(laser.max()) + 1
    b = np.minimum((az / (2 * np.pi) * nbins).astype(int), nbins - 1)
    curves = np.full((K, nbins), np.nan + 0j)
    for k in range(K):
        sel = laser == k
        s = np.bincount(b[sel], weights=z[sel].real, minlength=nbins) + 1j * np.bincount(b[sel], weights=z[sel].imag, minlength=nbins)
        cnt = np.bincount(b[sel], minlength=nbins)
        ok = cnt >= 5
        curves[k, ok] = s[ok] / np.abs(s[ok])
    # drift relative to each laser's mean phase
    mean = np.nanmean(curves, axis=1)
    drift = curves * np.conj(mean / np.abs(mean))[:, None]
    ang = np.angle(drift)                                         # rad of the unit phase (2 pi = one unit)

    def corr(i, j):
        ok = np.isfinite(ang[i]) & np.isfinite(ang[j])
        if ok.sum() < 20:
            return np.nan
        a_, b_ = ang[i, ok], ang[j, ok]
        return float(np.corrcoef(np.sin(a_), np.sin(b_))[0, 1])

    same, other, adj = [], [], []
    for i in range(min(K, 64)):
        for j in range(i + 1, min(K, 64)):
            c = corr(i, j)
            if not np.isfinite(c):
                continue
            (same if (i < 32) == (j < 32) else other).append(c)
            if j == i + 1:
                adj.append(c)
    # variance of each laser's drift explained by its block's mean drift (other lasers of the block)
    expl = []
    for i in range(min(K, 64)):
        blk = [j for j in range(min(K, 64)) if (j < 32) == (i < 32) and j != i]
        bm = np.nanmean(drift[blk], axis=0)
        ok = np.isfinite(ang[i]) & np.isfinite(bm)
        if ok.sum() < 20:
            continue
        resid = np.angle(drift[i, ok] * np.conj(bm[ok] / np.abs(bm[ok])))
        expl.append((float(np.std(ang[i, ok])), float(np.std(resid))))
    e = np.array(expl)
    return dict(corr_same_block=float(np.mean(same)), corr_other_block=float(np.mean(other)),
                corr_adjacent=float(np.nanmean(adj)), drift_std_units=float(e[:, 0].mean() / (2 * np.pi)),
                resid_std_after_block_mean_units=float(e[:, 1].mean() / (2 * np.pi)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--stride", type=int, default=800)
    ap.add_argument("--bins", type=int, default=72)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
    sel = list(range(0, len(files), args.stride))[: args.frames]
    z = np.load(CACHE / "08.npz")
    sens = dict(m=z["m"], a=z["a"], c=z["c"])
    rows = []
    for fi in sel:
        r = frame(str(files[fi]), fi, sens, args.bins)
        rows.append(r)
        print(files[fi].stem, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
    summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print("summary", json.dumps({k: round(v, 4) for k, v in summ.items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(summary=summ, frames=rows), indent=1))


if __name__ == "__main__":
    main()
