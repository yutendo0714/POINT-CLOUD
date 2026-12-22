"""Why do the anchor-centre controls lose more at coarse rates? (2026-12-22, EXP-0263-0264's reading; CPU, data only.)

EXP-0263 (the components centred on a shared prediction, bounded correction) and EXP-0264 (centred on the neighbours,
free correction) both lose more at coarse rates than at fine ones (+1.5 -> +4.0% and +1.7 -> +3.5% from posQ 4 to 64,
against 0254: neighbours + 0.01 tanh). The reading: at coarse rates more returns fall in exactly the cell of a decoded
neighbour's range, so a component sitting exactly there is worth more. Measured here: per posQ, the share of returns
whose true range lies within half a cell (the ray's cell, posQ / sum |d_i|) of a decoded neighbour's range - the
laser's previous return (L1) and the return of the row above nearest in azimuth (U) - i.e. whose range symbol a
component placed exactly at that neighbour's decoded range would hit.

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/analysis/neighbour_cell_share.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.sensor import read_lattice  # noqa: E402

OFF_MM = 131072.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 8.0, 16.0, 32.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-HB215/neighbour_cell_share.json")
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][:a.frames]
    acc = {f"{q:g}": np.zeros(4) for q in a.posq}          # n, hit L1, hit U, hit either
    for f in files:
        xyz, laser = read_lattice(f)
        r = np.linalg.norm(xyz, axis=1)
        d = xyz / r[:, None]
        az = np.arctan2(xyz[:, 1], xyz[:, 0])
        prev = np.r_[-1, np.arange(len(xyz) - 1)]
        prev[np.r_[True, laser[1:] != laser[:-1]]] = -1
        up = np.full(len(xyz), -1)
        for k in np.unique(laser):
            if k - 1 not in laser:
                continue
            ii = np.nonzero(laser == k)[0]
            jj = np.nonzero(laser == k - 1)[0]
            o = np.argsort(az[jj])
            ja, js = az[jj][o], jj[o]
            c = np.clip(np.searchsorted(ja, az[ii]), 1, len(ja) - 1)
            pick = np.where(np.abs(ja[c] - az[ii]) < np.abs(ja[c - 1] - az[ii]), c, c - 1)
            up[ii] = js[pick]
        for q in a.posq:
            cen = (np.round((xyz * 1000.0 + OFF_MM) / q) * q - OFF_MM) / 1000.0
            rd = np.linalg.norm(cen, axis=1)
            half = 0.5 * q / 1000.0 / np.abs(d).sum(1)
            ok = (prev >= 0) & (up >= 0)
            h1 = ok & (np.abs(r - rd[np.maximum(prev, 0)]) < half)
            hu = ok & (np.abs(r - rd[np.maximum(up, 0)]) < half)
            acc[f"{q:g}"] += [ok.sum(), h1.sum(), hu.sum(), (h1 | hu).sum()]
        print(Path(f).stem, flush=True)
    out = {}
    for key, v in acc.items():
        out[key] = dict(returns=int(v[0]), l1=float(v[1] / v[0]), u=float(v[2] / v[0]), either=float(v[3] / v[0]))
        print(f"posQ {key:>2}: the return's range within half a cell of L1's decoded range {v[1] / v[0]:.1%}, of U's "
              f"{v[2] / v[0]:.1%}, of either {v[3] / v[0]:.1%} ({int(v[0])} returns)")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
