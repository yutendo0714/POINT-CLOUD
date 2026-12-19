"""Projection (2026-12-20, ANA-0025 section 5): HB-200's per-sector split re-chosen with a lower lambda, each choice
costed as its decomposed estimate plus c bits per interrupted row (the border cost after HB-205 / HB-206, from the
measured parts: lattice context ~12, steps ~8-11, octree ~4), against the adopted lambda-45 exact (dev, 0254 / 0202).

  python scripts/analysis/hb206_lambda_projection.py
"""
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[2])
import json, sys
import numpy as np
sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, "src"); sys.path.insert(0, "scripts/lattice"); sys.path.insert(0, "scripts/anypcc")
import laser_split_sectors as S
S.OCT_FRAMING[0] = 300.0
OUT = S.OUT
lat = {r["file"]: r for r in json.loads((OUT / "sec_lattice_EXP-0254_s20.json").read_text())}
octr = {r["file"]: r for r in json.loads((OUT / "sec_octree_EXP-0202_s20.json").read_text())}
ex = {r["file"]: r for r in json.loads((OUT / "sec_exact_EXP-0254_s20_lam45_fr300.json").read_text())}
files = [f for f in lat if f in octr and f in ex]
c_border = {"32": 25.0, "64": 24.0}
for qs in ("32", "64"):
    n = np.array([lat[f]["n"] for f in files], float)
    L0 = np.array([(np.sum(octr[f]["bits"][qs]["0"]) + S.HDR + 8.0 * S.OCT_FRAMING[0]) for f in files]) / n
    L64 = np.array([(np.sum(lat[f]["bits"][qs]) + lat[f]["steps"]["64"] + S.HDR) for f in files]) / n
    hb199_ex = np.array([ex[f][f"{qs}_1"]["bpp"] for f in files])      # HB-199 exact (one split per frame)
    cur = np.array([min(ex[f][f"{qs}_16"]["bpp"], ex[f][f"{qs}_1"]["bpp"]) for f in files])   # adopted HB-200 exact
    print(f"posQ {qs}: {len(files)} frames; HB-199 exact {hb199_ex.mean():.4f}, HB-200 exact (lambda 45) {cur.mean():.4f} "
          f"({100 * (cur.mean() / hb199_ex.mean() - 1):+.2f}%)")
    for lam in (45, 35, 30, 25, 20, 15, 10):
        proj, nint = [], []
        for i, f in enumerate(files):
            tb, Ls = S.choose_dp(lat[f], octr[f], qs, 16, lam)
            it = int(np.abs(np.diff(np.r_[Ls, Ls[0]])).sum())
            dec = tb - lam * it                                    # the decomposed estimate of that choice
            proj.append(min((dec + c_border[qs] * it) / n[i], hb199_ex[i]))
            nint.append(it)
        proj = np.array(proj)
        print(f"   lambda {lam:>2}: interruptions {np.mean(nint):5.1f}, projected {proj.mean():.4f} "
              f"({100 * (proj.mean() / hb199_ex.mean() - 1):+.2f}% vs HB-199, {100 * (proj.mean() / cur.mean() - 1):+.2f}% vs adopted HB-200)")
