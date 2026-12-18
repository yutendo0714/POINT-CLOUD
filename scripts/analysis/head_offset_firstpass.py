"""HB-175 first pass (2026-12-18, ANA-0024 section 4.9): send the chain heads' azimuth offsets. In the tiled models the
first return of each (laser, sector) chain aims its ray at the nominal azimuth (start azimuth + 0.09 deg x the steps'
sum), which drifts (HB-169, ~10-16 mrad rms); the real codec then pays 21.0 / 9.3 / 3.7 lateral bits per head (74 / 27 / 6%
escapes, posQ 4 / 16 / 64; 0228 on 08/000400, codec_vs_estimate.py) against ~1.2 / 0.6 / 0.3 elsewhere - 1.26 / 0.85 /
0.56% of the frame (the model's estimate counts an escape as +16 bits and hid most of it).

Per head (the first return of each (laser, sector) chain, 8 sectors, the sector from the nominal azimuth as
build_context): the offset delta = true azimuth (motion undone) - nominal, and the residual under decodable predictors,
coded in order sector by sector, laser by laser within a sector:
  nominal   0 (today)
  prev      the same laser's previous head's offset (the drift is smooth along a laser)
  lin       prev + its last increment along the laser (linear drift)
  scale     prev x u / u_prev (drift proportional to the steps' sum: a per-laser unit scale)
  above     prev + the increment of the laser above between the same two sectors (a shared rotation-rate change)
The cost of the quantised residual (step D = posQ / 20 m: one voxel at 20 m) under a Laplace law with the frame's own
mean |residual| (adaptive in practice), and the saving against the codec's head costs above.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" python scripts/analysis/head_offset_firstpass.py --stride 100
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import UNIT, undo_motion  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.model import wrap_pi  # noqa: E402

PREDS = ["nominal", "prev", "lin", "scale", "above"]


def laplace_bits(res: np.ndarray, D: float) -> float:
    """Mean ideal bits of round(res / D) under a discrete Laplace law with the sample's own scale."""
    k = np.round(res / D)
    b = max(np.mean(np.abs(k)), 1e-3)
    th = math.exp(-1.0 / b)                                   # P(k) = (1 - th) / (1 + th) th^|k|
    return float(np.mean(-np.log2((1 - th) / (1 + th)) - np.abs(k) * math.log2(th)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--sectors", type=int, default=8)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--rref", type=float, default=20.0, help="the step D = posQ / rref")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)]
    S = a.sectors
    allres = {p: [] for p in PREDS}
    per_frame = {p: [] for p in PREDS}
    n_heads = []
    for fi, f in enumerate(files):
        b = collate([LatticeFrames([f])[0]])
        laser, u, th0 = b["laser"].numpy(), b["u"].numpy(), b["th0"].numpy()
        qt = undo_motion(b["m"], b["p"]).numpy()
        nom = th0 + UNIT * u
        delta = wrap_pi(torch.from_numpy(np.arctan2(qt[:, 1], qt[:, 0]) - nom)).numpy()
        sec = np.floor(S * np.mod(nom - math.pi, 2 * math.pi) / (2 * math.pi)).astype(int).clip(0, S - 1)
        K = int(laser.max()) + 1
        H = np.full((K, S), np.nan)                       # head offsets
        U = np.full((K, S), np.nan)                       # head steps' sums
        for k in range(K):
            ix = np.where(laser == k)[0]
            if not len(ix):
                continue
            sk = sec[ix]
            first = np.r_[True, sk[1:] != sk[:-1]]
            for j in ix[first]:
                if np.isnan(H[k, sec[j]]):
                    H[k, sec[j]] = delta[j]
                    U[k, sec[j]] = u[j]
        # chains in decoding order: the sector holding u = 0 first along each laser, then the following sectors
        res = {p: [] for p in PREDS}
        for k in range(K):
            order = [s for s in np.argsort(U[k]) if np.isfinite(U[k, s])]
            for t, s in enumerate(order):
                d = H[k, s]
                res["nominal"].append(d)
                if t == 0:
                    for p in PREDS[1:]:
                        res[p].append(d)                  # the laser's first return: nominal (u ~ 0)
                    continue
                sp = order[t - 1]
                prev = H[k, sp]
                res["prev"].append(d - prev)
                lin = prev + (prev - H[k, order[t - 2]] if t >= 2 else 0.0)
                res["lin"].append(d - lin)
                sc = prev * U[k, s] / U[k, sp] if U[k, sp] > 50 else prev
                res["scale"].append(d - sc)
                if k >= 1 and np.isfinite(H[k - 1, s]) and np.isfinite(H[k - 1, sp]):
                    res["above"].append(d - (prev + H[k - 1, s] - H[k - 1, sp]))
                else:
                    res["above"].append(d - prev)
        n_heads.append(len(res["nominal"]))
        for p in PREDS:
            r = np.array(res[p])
            allres[p].append(r)
            per_frame[p].append(r)
        if fi % 10 == 0:
            print(f"[{fi + 1}/{len(files)}] {Path(f).stem}: {n_heads[-1]} heads, rms nominal "
                  f"{np.sqrt(np.mean(np.array(res['nominal']) ** 2)) * 1e3:.2f} mrad", flush=True)
    out = {"frames": len(files), "heads_per_frame": float(np.mean(n_heads)), "preds": {}}
    print(f"\n{len(files)} frames of 08, {np.mean(n_heads):.0f} chain heads per frame ({S} sectors)")
    for p in PREDS:
        r = np.concatenate(allres[p])
        e = {"rms_mrad": float(np.sqrt(np.mean(r ** 2)) * 1e3), "median_abs_mrad": float(np.median(np.abs(r)) * 1e3)}
        for q in a.posq:
            D = q / 1000.0 / a.rref
            e[f"bits_q{q:g}"] = float(np.mean([laplace_bits(x, D) for x in per_frame[p]]))
        out["preds"][p] = e
        print(f"  {p:8s} rms {e['rms_mrad']:6.2f} mrad, median |.| {e['median_abs_mrad']:6.2f} mrad | bits per head "
              + ", ".join(f"posQ {q:g}: {e[f'bits_q{q:g}']:.2f}" for q in a.posq))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
