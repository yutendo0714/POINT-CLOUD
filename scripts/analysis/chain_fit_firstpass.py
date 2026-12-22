"""HB-216's 1D branch, first pass (2026-12-22): can a least-squares fit along the laser's own chain (the acquisition
graph's chain edges: the previous decoded returns of the same laser, in firing order) predict a smooth return's range
below the voxel's quantisation at coarse rates? (CPU; the model's bits for comparison.)

HB-216's plane through the chain and the two rows above lost (posQ 16 / 64: 6.5 / 7.6 bits vs the model's 2.7 / 1.4):
the rows above are nearly parallel ring arcs 0.4 deg apart, so the plane's tilt is undetermined. Along the chain the
spread is the firings' (0.09-deg units, exact from the decoded step classes), but decoding is causal, so the fit is an
extrapolation one firing ahead: with n equally spaced returns of noise s, a line's prediction has a standard deviation
~ s * sqrt(1/n + ((n + 1)/2)^2 / S_xx) (0.52 s at n = 16, 0.37 s at 32), against s for copying the previous return.
s is the decoded range's quantisation along the ray (~0.29 posQ) - at posQ 64 ~ 18 mm, near KITTI's range noise
(9-16 mm, ANA-0028), so a long fit could reach a range cost well under the model's 1.4 bits on smooth returns.

Per smooth return of dev frames (08; |r - r_prev| < 1% r, as superres_firstpass.py): the laser's previous returns in
firing order, decoded (voxel centres at posQ, their range), as far back as the decoded ranges stay on one surface
(consecutive changes < 3%), at most N; fits of the decoded range against the firing azimuth u (exact units), predicted
at the target's u:
  l1    - the previous return's decoded range (copy);
  linN  - a line through the last N (8 / 16 / 32) of the run (>= 4 returns);
  quadN - a parabola through the last N (16 / 32) of the run (>= 8 returns).
Cost of each: a Gaussian of sigma^2 = (s_a * sd_pred)^2 + s_b^2 over the ray's voxel cells (posQ / sum |d_i|, a random
phase), sd_pred the fit's own prediction error from its residuals (decodable), (s_a, s_b) fitted on the same points
(optimistic by that much); against the model's range bits (model.last_parts[0]) on the same points. Reported with
the share of points where the fit is cheaper and the per-point minimum of the two (an oracle: an upper bound on what a
mixture component at the fit could give, if the model's own components were left as they are).

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/chain_fit_firstpass.py --run EXP-0254
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from inter_gain_by_kind import load_run  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from superres_firstpass import cell_bits  # noqa: E402
from train_lattice import frames_for, with_feedback, with_messages  # noqa: E402

NMAX = 32


def back_indices(lz: np.ndarray, t: np.ndarray, nmax: int) -> np.ndarray:
    """(T, nmax) indices of each target's previous returns of the same laser (column 0 = the previous one); -1 where
    the laser has none (the file order is laser by laser, firing order)."""
    idx = t[:, None] - np.arange(1, nmax + 1)[None, :]
    ok = idx >= 0
    idx = np.where(ok, idx, 0)
    ok &= lz[idx] == lz[t][:, None]
    return np.where(ok, idx, -1)


def surface_run(rd: np.ndarray, idx: np.ndarray, tol: float = 0.03) -> np.ndarray:
    """(T, nmax) mask of the returns on the previous return's surface: walking back, consecutive decoded ranges
    within tol (relative); stops at the first break or missing return."""
    T, n = idx.shape
    r = np.where(idx >= 0, rd[np.maximum(idx, 0)], np.nan)
    ok = np.zeros((T, n), dtype=bool)
    ok[:, 0] = idx[:, 0] >= 0
    for j in range(1, n):
        step = np.abs(r[:, j] - r[:, j - 1]) < tol * np.abs(r[:, j - 1])
        ok[:, j] = ok[:, j - 1] & (idx[:, j] >= 0) & step
    return ok


def poly_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray, deg: int):
    """Weighted (0/1) LS per row of y ~ poly(x) of degree deg; the value at x = 0 and its standard deviation from the
    residuals. NaN where fewer than deg + 3 points or singular."""
    T = x.shape[0]
    n = w.sum(1)
    X = np.stack([x ** k for k in range(deg + 1)], -1) * w[..., None]          # (T, m, deg+1)
    A = np.einsum("tmi,tmj->tij", X, X)
    bvec = np.einsum("tmi,tm->ti", X, np.where(w, y, 0.0))
    pred = np.full(T, np.nan)
    sd = np.full(T, np.nan)
    good = n >= deg + 3
    det = np.linalg.det(A[good])
    gi = np.nonzero(good)[0][np.abs(det) > 1e-9]
    if len(gi) == 0:
        return pred, sd
    Ainv = np.linalg.inv(A[gi])
    coef = np.einsum("tij,tj->ti", Ainv, bvec[gi])
    fit = np.einsum("tmi,ti->tm", np.stack([x[gi] ** k for k in range(deg + 1)], -1), coef)
    res = np.where(w[gi], y[gi] - fit, 0.0)
    s2 = (res ** 2).sum(1) / np.maximum(n[gi] - deg - 1, 1)
    pred[gi] = coef[:, 0]
    sd[gi] = np.sqrt(np.maximum(s2 * Ainv[:, 0, 0], 0.0))
    return pred, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0254")
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-HB215/chain_fit_firstpass.json")
    a = ap.parse_args()
    model, kw, fb = load_run(a.run, "cpu")
    from pcc.data import lidar
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][:a.frames]
    rng = np.random.default_rng(0)
    variants = ["l1", "lin8", "lin16", "lin32", "quad16", "quad32"]
    acc = {f"{q:g}": {k: [] for k in ["e", "sd", "delta", "mbits", "dist", "run"]} for q in a.posq}
    for f in files:
        b = collate([frames_for([f], kw)[0]])
        p = b["p"].numpy().astype(np.float64)
        lz = b["laser"].numpy()
        u = b["u"].numpy().astype(np.float64)
        r = np.linalg.norm(p, axis=1)
        d = p / r[:, None]
        prev = np.r_[-1, np.arange(len(p) - 1)]
        prev[np.r_[True, lz[1:] != lz[:-1]]] = -1
        sel = np.nonzero((prev >= 0) & (np.abs(r - r[np.maximum(prev, 0)]) < 0.01 * r))[0]
        idx = back_indices(lz, sel, NMAX)
        with torch.no_grad():
            for q in a.posq:
                key = f"{q:g}"
                ctx = build_context({k_: v for k_, v in b.items()}, q, **kw)
                model(with_messages(with_feedback(ctx, fb, b, q, kw), model))
                mb = model.last_parts[0].cpu().numpy()
                cen = (np.round((p * 1000.0 + OFF_MM) / q) * q - OFF_MM) / 1000.0
                rd = np.linalg.norm(cen, axis=1)
                run = surface_run(rd, idx)
                x = np.where(idx >= 0, u[np.maximum(idx, 0)] - u[sel][:, None], 0.0)
                y = np.where(idx >= 0, rd[np.maximum(idx, 0)], 0.0)
                E, S = {}, {}
                E["l1"], S["l1"] = r[sel] - rd[idx[:, 0]], np.zeros(len(sel))
                for name, deg, n in [("lin8", 1, 8), ("lin16", 1, 16), ("lin32", 1, 32), ("quad16", 2, 16),
                                     ("quad32", 2, 32)]:
                    w = run[:, :n]
                    pr, sd = poly_fit(x[:, :n], y[:, :n], w, deg)
                    E[name], S[name] = r[sel] - pr, sd
                A = acc[key]
                A["e"].append(np.stack([E[v] * 1000.0 for v in variants], 1))
                A["sd"].append(np.stack([S[v] * 1000.0 for v in variants], 1))
                A["delta"].append(q / np.abs(d[sel]).sum(1))
                A["mbits"].append(mb[sel])
                A["dist"].append(r[sel])
                A["run"].append(run.sum(1))
        print(Path(f).stem, len(sel), flush=True)
    out = {}
    for key, A in acc.items():
        e, sd = np.concatenate(A["e"]), np.concatenate(A["sd"])
        delta, mb, dist, runl = (np.concatenate(A[x]) for x in ["delta", "mbits", "dist", "run"])
        ok = np.all(np.isfinite(e), 1)                    # points where every fit exists (run >= 8 for quad)
        ph = rng.random(len(e))
        res = dict(points=int(len(e)), compared=int(ok.sum()), median_run=float(np.median(runl)),
                   model_bits=float(mb[ok].mean()), variants={})
        print(f"posQ {key}: {len(e)} smooth returns, {ok.sum()} with every fit (median surface run {np.median(runl):.0f}); "
              f"the model's range bits on them {mb[ok].mean():.3f}")
        for j, v in enumerate(variants):
            ee, ss = e[ok, j], sd[ok, j]
            best = None
            for sa in ([0.0] if v == "l1" else [0.5, 1.0, 1.5, 2.0, 3.0]):
                for sb in [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0]:
                    bb = cell_bits(ee, np.sqrt((sa * ss) ** 2 + sb ** 2), delta[ok], ph[ok]).mean()
                    if best is None or bb < best[0]:
                        best = (bb, sa, sb)
            lb = cell_bits(ee, np.sqrt((best[1] * ss) ** 2 + best[2] ** 2), delta[ok], ph[ok])
            mad = 1.4826 * np.median(np.abs(ee - np.median(ee)))
            row = dict(err_mad_mm=float(mad), err_median_mm=float(np.median(ee)), bits=float(lb.mean()),
                       sa=best[1], sb=best[2], cheaper_share=float((lb < mb[ok]).mean()),
                       oracle_min_bits=float(np.minimum(lb, mb[ok]).mean()), by_dist={})
            for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 200)]:
                mm = (dist[ok] >= lo) & (dist[ok] < hi)
                if mm.sum() > 100:
                    row["by_dist"][f"{lo}-{hi}"] = dict(
                        share=float(mm.mean()), bits=float(lb[mm].mean()), model=float(mb[ok][mm].mean()),
                        mad=float(1.4826 * np.median(np.abs(ee[mm] - np.median(ee[mm])))),
                        oracle=float(np.minimum(lb[mm], mb[ok][mm]).mean()))
            res["variants"][v] = row
            print(f"  {v:>6}: error MAD {mad:6.1f} mm (median {np.median(ee):+.1f}), cost {lb.mean():.3f} bits "
                  f"(sigma = {best[1]} sd + {best[2]} mm), cheaper than the model on {row['cheaper_share']:.0%}, "
                  f"per-point minimum {row['oracle_min_bits']:.3f}")
            for kk, vv in row["by_dist"].items():
                print(f"      {kk:>6} m ({vv['share']:.0%}): {vv['bits']:.3f} vs model {vv['model']:.3f}, MAD {vv['mad']:.1f} mm,"
                      f" min {vv['oracle']:.3f}")
        out[key] = res
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
