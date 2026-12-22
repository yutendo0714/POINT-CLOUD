"""HB-216 first pass (2026-12-22): can the decoded neighbours of the acquisition graph, averaged, predict a smooth
return's range below the voxel size at coarse rates? (CPU; the model's bits for comparison.)

range_noise_floor.py: on smooth stretches KITTI's range noise is 9-16 mm (2-40 m), so a return whose surface were known
would cost 0.1-0.8 bits of range at posQ 64 and ~2 at 16 - the lattice's model spends ~1.4 / ~2.8 (0238, the smooth
class). At coarse rates the limit is not the sensor but the decoded neighbours' quantisation (+-posQ / 2 each). Many
neighbours on the same surface, fitted together, average that out (~1 / sqrt(n)).

Per point of dev frames (08), in decoding order (raster, top laser first): the voxel centres of its decoded neighbours on
the acquisition graph - the laser's 8 previous returns and the returns of the 2 rows above within 6 returns of its
azimuth - those within 3% of the previous return's range (one surface); a least-squares plane through them (>= 6) and
its crossing with the target's ray (true direction; the lateral is the other symbol); the error along the ray. Its
cost: a Gaussian of sigma^2 = (s_a * rms_fit)^2 + s_b^2 over cells of the ray's voxel crossings (posQ / sum |d_i|, a
random offset), (s_a, s_b) fitted on the same points (optimistic by that much). Against: the model's range bits
(0254, model.last_parts) on the same smooth points (the range change from the previous return < 1%).

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/superres_firstpass.py --run EXP-0254
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from inter_gain_by_kind import load_run  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import frames_for, with_feedback, with_messages  # noqa: E402

PREV, ROWS, WIN = 8, 2, 6


def fit_predict(cen: np.ndarray, d: np.ndarray, r_l1: np.ndarray, nb: list[np.ndarray]):
    """Per target: the LS plane through its neighbours' centres (rows of cen indexed by nb[t]) within 3% of the
    previous return's range, crossed with the ray d -> (range, fit rms, n); NaN where < 6 or degenerate."""
    T = len(nb)
    rh, rms, nn = np.full(T, np.nan), np.full(T, np.nan), np.zeros(T, dtype=np.int64)
    for t in range(T):
        idx = nb[t]
        if len(idx) < 6 or not np.isfinite(r_l1[t]):
            continue
        P = cen[idx]
        rr = np.linalg.norm(P, axis=1)
        P = P[np.abs(rr - r_l1[t]) < 0.03 * r_l1[t]]
        if len(P) < 6:
            continue
        mu = P.mean(0)
        U, S, Vt = np.linalg.svd(P - mu, full_matrices=False)
        nrm = Vt[2]
        if S[1] < 1e-3 * max(S[0], 1e-9):            # collinear neighbours: no plane
            continue
        den = nrm @ d[t]
        if abs(den) < 0.05:                           # grazing
            continue
        rh[t] = (nrm @ mu) / den
        rms[t] = S[2] / math.sqrt(len(P))
        nn[t] = len(P)
    return rh, rms, nn


def cell_bits(e: np.ndarray, sig: np.ndarray, delta: np.ndarray, u: np.ndarray) -> np.ndarray:
    lo = np.floor((e - u * delta) / delta) * delta + u * delta
    p = norm.cdf((lo + delta) / sig) - norm.cdf(lo / sig)
    return -np.log2(np.clip(p, 1e-12, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0254")
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-HB215/superres_firstpass.json")
    a = ap.parse_args()
    model, kw, fb = load_run(a.run, "cpu")
    from pcc.data import lidar
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][:a.frames]
    rng = np.random.default_rng(0)
    acc = {f"{q:g}": dict(e=[], rms=[], n=[], delta=[], mbits=[], dist=[]) for q in a.posq}
    for f in files:
        b = collate([frames_for([f], kw)[0]])
        p = b["p"].numpy().astype(np.float64)
        lz = b["laser"].numpy()
        r = np.linalg.norm(p, axis=1)
        d = p / r[:, None]
        # the laser's previous return in decoding order (file order is laser by laser, firing order)
        prev = np.r_[-1, np.arange(len(p) - 1)]
        prev[np.r_[True, lz[1:] != lz[:-1]]] = -1
        smooth = (prev >= 0) & (np.abs(r - r[np.maximum(prev, 0)]) < 0.01 * r)
        az = np.arctan2(p[:, 1], p[:, 0])
        rows = {}
        for k in np.unique(lz):
            ii = np.nonzero(lz == k)[0]
            o = np.argsort(az[ii])
            rows[k] = (ii[o], az[ii][o])
        # neighbours (indices) per smooth point: 8 previous of its laser + the 2 rows above around its azimuth
        sel = np.nonzero(smooth)[0]
        sel = sel[rng.random(len(sel)) < 0.25]                      # a quarter of the smooth points (time)
        nbs = []
        for t in sel:
            k = lz[t]
            own = np.arange(max(t - PREV, 0), t)
            own = own[lz[own] == k]
            parts = [own]
            for o_ in range(1, ROWS + 1):
                if k - o_ in rows:
                    ii, aa = rows[k - o_]
                    c = np.searchsorted(aa, az[t])
                    parts.append(ii[max(c - WIN, 0):c + WIN])
            nbs.append(np.concatenate(parts))
        with torch.no_grad():
            for q in a.posq:
                key = f"{q:g}"
                bits_ctx = build_context({k_: v for k_, v in b.items()}, q, **kw)
                model(with_messages(with_feedback(bits_ctx, fb, b, q, kw), model))
                rng_bits = model.last_parts[0].cpu().numpy()
                cen = (np.round((p * 1000.0 + OFF_MM) / q) * q - OFF_MM) / 1000.0
                rh, rms, nn = fit_predict(cen, d[sel], r[np.maximum(prev[sel], 0)], nbs)
                ok = np.isfinite(rh)
                A = acc[key]
                A["e"].append(((r[sel] - rh) * 1000.0)[ok])
                A["rms"].append((rms * 1000.0)[ok])
                A["n"].append(nn[ok])
                A["delta"].append((q / np.abs(d[sel]).sum(1))[ok])
                A["mbits"].append(rng_bits[sel][ok])
                A["dist"].append(r[sel][ok])
        print(Path(f).stem, len(sel), flush=True)
    out = {}
    for key, A in acc.items():
        e, rms, n, delta, mb, dist = (np.concatenate(A[x]) for x in ["e", "rms", "n", "delta", "mbits", "dist"])
        u = rng.random(len(e))
        best = None
        for sa in [0.5, 1.0, 1.5, 2.0, 3.0]:
            for sb in [2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]:
                sig = np.sqrt((sa * rms) ** 2 + sb ** 2)
                bb = cell_bits(e, sig, delta, u).mean()
                if best is None or bb < best[0]:
                    best = (bb, sa, sb)
        sig = np.sqrt((best[1] * rms) ** 2 + best[2] ** 2)
        lb = cell_bits(e, sig, delta, u)
        mad = 1.4826 * np.median(np.abs(e - np.median(e)))
        row = dict(points=int(len(e)), covered=None, err_mad_mm=float(mad), ls_bits=float(lb.mean()),
                   model_bits=float(mb.mean()), sa=best[1], sb=best[2],
                   by_dist={})
        for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 200)]:
            mm = (dist >= lo) & (dist < hi)
            if mm.sum() > 100:
                row["by_dist"][f"{lo}-{hi}"] = dict(share=float(mm.mean()), ls=float(lb[mm].mean()),
                                                    model=float(mb[mm].mean()),
                                                    mad=float(1.4826 * np.median(np.abs(e[mm] - np.median(e[mm])))))
        # where the plane is better than the model
        row["ls_better_share"] = float((lb < mb).mean())
        row["oracle_min_bits"] = float(np.minimum(lb, mb).mean())
        out[key] = row
        print(f"posQ {key}: {len(e)} smooth points with a plane; error MAD {mad:.1f} mm; LS plane {lb.mean():.3f} bits vs "
              f"the model {mb.mean():.3f} (range bits); LS cheaper on {row['ls_better_share']:.0%}, the per-point "
              f"minimum {row['oracle_min_bits']:.3f} (oracle); sigma = ({best[1]} rms, {best[2]} mm)")
        for kk, v in row["by_dist"].items():
            print(f"  {kk:>6} m ({v['share']:.0%}): LS {v['ls']:.3f} vs model {v['model']:.3f}, error MAD {v['mad']:.1f} mm")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
