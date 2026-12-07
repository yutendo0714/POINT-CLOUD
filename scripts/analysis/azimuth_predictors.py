"""Why is the predicted azimuth off by ~0.09 mrad even far away (where the decoded voxel centres are precise)?
(bottom-up, 2026-12-08; the lateral correction is the largest part of the lattice coder's ray cost, ANA-0015)

Per laser, the offset of each return from its nominal unit lattice, off_j = theta_j - UNIT * u_j (u: cumulative units
from the step classes). The current predictor is the median of the 8 previous decoded offsets. Compared, on the true
azimuths (the decoder's would add the voxel quantisation) and on the decoded voxel centres:
  med8 (current), mean8, last (previous return), lin8 (line through the 8 previous offsets, extrapolated),
  ewma (exponential average), and the median of 16.
Reported: |error| p50 / p90 in mrad by range, and the autocorrelation of the offset increments.

  source env/activate.sh
  python scripts/analysis/azimuth_predictors.py --frames 5 --stride 800 --posq 4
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
OFF_MM = 131072.0
CACHE = ROOT / "outputs" / "cache" / "kitti_sensor"
RB = np.array([10.0, 20.0, 40.0])


def kalman(off, rng, posq, q_mrad, j_mrad):
    """Random-walk state (the lattice's local phase) observed through each decoded return with noise = firing jitter
    j + the voxel quantisation seen at that range (posQ / sqrt(12) / r, decodable from the decoded range). Prediction
    for return j uses returns < j only."""
    n = len(off)
    Q = (q_mrad * 1e-3) ** 2
    x, P = np.nan, 1.0
    out = np.full(n, np.nan)
    for j in range(n):
        out[j] = x
        R = (j_mrad * 1e-3) ** 2 + (posq / 1000.0 / math.sqrt(12) / max(rng[j], 0.5)) ** 2
        if not np.isfinite(x):
            x, P = off[j], R
            continue
        Pm = P + Q
        K = Pm / (Pm + R)
        x = x + K * (off[j] - x)
        P = (1 - K) * Pm
    return out


def predictors(off, rng=None, posq=4.0):
    """off: (n,) offsets of one laser (true or decoded); predictions for each return from the previous ones."""
    n = len(off)
    P = {}
    if rng is not None:
        for qm, jm in ((0.02, 0.01), (0.03, 0.02), (0.05, 0.02), (0.03, 0.04)):
            P[f"kf{qm:g}_{jm:g}"] = kalman(off, rng, posq, qm, jm)
    pad = np.r_[np.full(16, np.nan), off]
    W8 = np.lib.stride_tricks.sliding_window_view(pad[8:], 8)[:n]       # previous 8 (pad[8+j : 16+j] = off[j-8 : j])
    W16 = np.lib.stride_tricks.sliding_window_view(pad, 16)[:n]
    with np.errstate(all="ignore"):
        P["med8"] = np.nanmedian(W8, 1)
        P["mean8"] = np.nanmean(W8, 1)
        P["med16"] = np.nanmedian(W16, 1)
        P["last"] = np.r_[np.nan, off[:-1]]
        x = np.arange(8) - 7.0
        ok = np.isfinite(W8).all(1)
        A = np.c_[np.ones(8), x]
        coef = np.linalg.lstsq(A, np.nan_to_num(W8).T, rcond=None)[0]   # (2, n)
        P["lin8"] = np.where(ok, coef[0] + coef[1] * 1.0, P["med8"])
        e = np.full(n, np.nan)
        acc = np.nan
        for j in range(n):
            e[j] = acc
            acc = off[j] if not np.isfinite(acc) else 0.7 * acc + 0.3 * off[j]
        P["ewma"] = e
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--stride", type=int, default=800)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
    sel = list(range(0, len(files), args.stride))[: args.frames]
    z = np.load(CACHE / "08.npz")
    errs = {}
    acf = []
    for fi in sel:
        p, laser = read_lattice(str(files[fi]))
        m = z["m"][fi]
        q = undo_motion(m, p, tproxy(np.arctan2(p[:, 1], p[:, 0])))
        vox = np.round((p * 1000 + OFF_MM) / args.posq)
        cen = (vox * args.posq - OFF_MM) / 1000.0
        qd = undo_motion(m, cen, tproxy(np.arctan2(cen[:, 1], cen[:, 0])))
        r = np.linalg.norm(p, axis=1)
        starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
        ends = np.r_[starts[1:], len(p)]
        for s, e in zip(starts, ends):
            if e - s < 50:
                continue
            tk = np.unwrap(np.mod(np.arctan2(q[s:e, 1], q[s:e, 0]), 2 * np.pi))
            u = np.r_[0, np.cumsum(np.maximum(np.round(np.diff(tk) / UNIT), 1))]
            off_t = tk - UNIT * u
            td = tk + np.angle(np.exp(1j * (np.arctan2(qd[s:e, 1], qd[s:e, 0]) - tk)))
            off_d = td - UNIT * u
            d_inc = np.diff(off_t)
            if len(d_inc) > 10:
                acf.append(np.corrcoef(d_inc[:-1], d_inc[1:])[0, 1])
            rdec = np.linalg.norm(cen[s:e], axis=1)                       # decoded range (decodable)
            for src, off in (("true", off_t), ("decoded", off_d)):
                P = predictors(off, rdec if src == "decoded" else np.full(e - s, 1e6), args.posq)
                for name, pr in P.items():
                    err = np.abs(pr - off_t) * 1e3                       # against the true azimuth
                    rb = np.searchsorted(RB, r[s:e])
                    for g in range(len(RB) + 1):
                        sel_ = (rb == g) & np.isfinite(err)
                        errs.setdefault((src, name, g), []).append(err[sel_])
    out = {}
    for (src, name, g), lst in errs.items():
        a = np.concatenate(lst)
        out.setdefault(src, {}).setdefault(name, {})[f"r{g}"] = (round(float(np.median(a)), 4), round(float(np.percentile(a, 90)), 4))
    for src in out:
        print(f"== offsets from {src} azimuths; |error| p50 / p90 (mrad) by range <10 / 10-20 / 20-40 / >40 m")
        for name, d in out[src].items():
            print(f"  {name:6s}", " ".join(f"{k}: {v[0]:.3f}/{v[1]:.3f}" for k, v in sorted(d.items())))
    print("lag-1 autocorrelation of the true offset increments:", round(float(np.nanmean(acf)), 3))
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(errors=out, acf=float(np.nanmean(acf))), indent=1))


if __name__ == "__main__":
    main()
