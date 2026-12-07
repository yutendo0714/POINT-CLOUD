"""L20 / L12 first pass (proposal 2026-12-07, HB-113 / HB-105): does the realised prediction error of the already
decoded neighbours on the acquisition graph (the previous firings, the laser above) tell how surprising the current
point is, beyond the local activity context? (Uncertainty propagated along the graph in its simplest form; the
error-energy context of CALIC.) If it does, the learned lattice coder could take the neighbours' realised residuals
as features (a second, decodable pass).

Setup as lattice_structure_firstpass.py (ANA-0012): every point coded as e = round((r - r_hat) / dr) along its exact
ray, r_hat = L1 (previous firing of the same laser), exact adaptive coder.
  A0  context = activity (|L1 - UL| + |U - UL|, as ANA-0012)
  A1  + the previous firing's own |e| (log2 bins)
  A2  + the two previous firings' |e|
  A3  + the |e| of the nearest firing of the laser above
  A4  A2 + A3
  E0  no activity, only the previous firing's |e| (error feedback alone)

  source env/activate.sh
  python scripts/analysis/l20_error_feedback.py --frames 10 --stride 400 --posq 4 16 \
      --out outputs/runs/FIRSTPASS/l20_error_feedback.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.lattice.sensor import read_lattice  # noqa: E402
from ray_model import adaptive_bits  # noqa: E402

OFF_MM = 131072.0


def code_bits(e, ctx):
    esc = np.abs(e) > 512
    return adaptive_bits(np.where(esc, 513, e), ctx) + 14.0 * esc.mean()


def ebin(e):
    return np.clip(np.floor(np.log2(np.abs(e) + 1)), 0, 7).astype(int)


def frame(path, posq):
    p, laser = read_lattice(path)
    N = len(p)
    r = np.linalg.norm(p, axis=1)
    u = p / r[:, None]
    dr = (posq / 1000.0) / np.abs(u).sum(1)
    rd = np.round(r / dr) * dr                                    # decoded range (its bin)
    az = np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * np.pi)
    ar = np.arange(N)
    same = lambda j: (j >= 0) & (j < N) & (laser[np.clip(j, 0, N - 1)] == laser)   # noqa: E731
    L1, L2 = ar - 1, ar - 2
    okL1, okL2 = same(L1), same(L2)
    key = laser * 10.0 + az
    order = np.argsort(key, kind="stable")
    ks = key[order]
    j0 = np.searchsorted(ks, (laser - 1) * 10.0 + az)
    cands = [order[np.clip(j0 + a_, 0, N - 1)] for a_ in (-1, 0)]
    d = np.stack([np.where(laser[c_] == laser - 1, np.abs(az[c_] - az), 9) for c_ in cands], 1)
    up = np.stack(cands, 1)[np.arange(N), d.argmin(1)]
    okU = d.min(1) < 0.02
    j1 = np.searchsorted(ks, (laser - 1) * 10.0 + az[np.clip(L1, 0, N - 1)])
    c2 = [order[np.clip(j1 + a_, 0, N - 1)] for a_ in (-1, 0)]
    d2 = np.stack([np.where(laser[c_] == laser - 1, np.abs(az[c_] - az[np.clip(L1, 0, N - 1)]), 9) for c_ in c2], 1)
    ul = np.stack(c2, 1)[np.arange(N), d2.argmin(1)]
    okUL = (d2.min(1) < 9) & okL1
    rL1, rU, rUL = rd[np.clip(L1, 0, N - 1)], rd[up], rd[ul]
    act = np.clip(np.floor(np.log2(np.abs(rL1 - rUL) / 0.01 + np.abs(rU - rUL) / 0.01 + 1)), 0, 8).astype(int)
    act = np.where(okL1 & okU & okUL, act, 9 + okL1.astype(int))
    pred = np.where(okL1, rL1, np.where(okU, rU, 10.0))
    e = np.round((r - pred) / dr).astype(np.int64)
    eb = ebin(e)
    e1 = np.where(okL1, eb[np.clip(L1, 0, N - 1)], 8)
    e2 = np.where(okL2, eb[np.clip(L2, 0, N - 1)], 8)
    eu = np.where(okU, eb[up], 8)
    out = dict(A0=code_bits(e, act), A1=code_bits(e, np.c_[act, e1]), A2=code_bits(e, np.c_[act, e1, e2]),
               A3=code_bits(e, np.c_[act, eu]), A4=code_bits(e, np.c_[act, e1, e2, eu]), E0=code_bits(e, e1))
    # how strongly the error magnitudes correlate along the laser and across lasers
    le = np.log2(np.abs(e) + 1)
    out["corr_prev"] = float(np.corrcoef(le[okL1], le[np.clip(L1, 0, N - 1)][okL1])[0, 1])
    out["corr_up"] = float(np.corrcoef(le[okU], le[up][okU])[0, 1])
    out["corr_act"] = float(np.corrcoef(le, act)[0, 1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[::args.stride][: args.frames]
    summ = {}
    for q in args.posq:
        rows = [frame(str(f), q) for f in files]
        summ[f"{q:g}"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(f"posQ {q:g}:", json.dumps({k: round(v, 4) for k, v in summ[f'{q:g}'].items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
