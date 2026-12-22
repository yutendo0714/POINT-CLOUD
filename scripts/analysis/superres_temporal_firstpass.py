"""HB-216 with the temporal edges, first pass (2026-12-22): does the previous scan supply what the current frame's
neighbours lack for a sub-voxel surface fit? (CPU; the inter model's bits for comparison.)

HB-216 (superres_firstpass.py) fitted a plane through the decoded neighbours on the acquisition graph (the laser's 8
previous returns, 2 rows above): it lost (posQ 16 / 64: 6.5 / 7.6 bits vs 2.7 / 1.4) because those neighbours are nearly
parallel ring arcs 0.4 deg apart - the plane's tilt is undetermined. The 1D fit along the chain lost too
(chain_fit_firstpass.py). The previous scan (the temporal edges) differs in two ways that multi-frame super-resolution
uses: (1) the ego-motion moves the lasers' cones, so the previous rings cross a surface at other heights (vertical
spread); (2) the previous scan was quantised on its own voxel grid, moved by the pose - its quantisation errors are
independent of the current grid's (sub-voxel shifts).

Per smooth return of dev frames (08; as superres_firstpass.py, a quarter of them): the current neighbours as there,
and the previous scan's decoded points (voxel centres at posQ in its frame, moved by the relative pose b["T"] - what
the decoder holds) within R of the point predicted from the previous return (its decoded range on the target's ray),
both within 3% of that range. Least-squares planes through (a) the current neighbours only, (b) the previous scan's
points only, (c) both (>= 6 points, not degenerate), crossed with the target's ray (true direction; the lateral is the
other symbol). Costs as superres_firstpass.py (a Gaussian over the ray's cells, (s_a, s_b) fitted on the same points),
against the inter model's range bits on the same points (EXP-0265: 0254's inter counterpart, 4 temporal slots per
row, the rows above and below of the previous scan; ground-truth poses as its evaluation).

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/superres_temporal_firstpass.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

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

PREV, ROWS, WIN = 8, 2, 6


def plane_cross(P: np.ndarray, d: np.ndarray):
    """LS plane through the points P (n, 3) crossed with the ray d from the origin -> (range, rms, ok)."""
    if len(P) < 6:
        return math.nan, math.nan
    mu = P.mean(0)
    _, S, Vt = np.linalg.svd(P - mu, full_matrices=False)
    if S[1] < 1e-3 * max(S[0], 1e-9):
        return math.nan, math.nan
    nrm = Vt[2]
    den = nrm @ d
    if abs(den) < 0.05:
        return math.nan, math.nan
    return (nrm @ mu) / den, S[2] / math.sqrt(len(P))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0265")
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--first", type=int, default=1, help="skip the sequence's first scan (no previous one)")
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 64.0])
    ap.add_argument("--radius", type=float, default=0.25, help="m, around the point predicted from the previous return")
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--out", default="outputs/runs/ANA-HB215/superres_temporal_firstpass.json")
    a = ap.parse_args()
    model, kw, fb = load_run(a.run, "cpu")
    from pcc.data import lidar
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)]
    files = files[a.first:a.first + a.frames]
    rng = np.random.default_rng(0)
    kinds = ["cur", "prev", "both"]
    acc = {f"{q:g}": dict(e={k: [] for k in kinds}, rms={k: [] for k in kinds}, delta=[], mbits=[], dist=[], nprev=[])
           for q in a.posq}
    for f in files:
        b = collate([frames_for([f], kw)[0]])
        p = b["p"].numpy().astype(np.float64)
        lz = b["laser"].numpy()
        r = np.linalg.norm(p, axis=1)
        d = p / r[:, None]
        prev = np.r_[-1, np.arange(len(p) - 1)]
        prev[np.r_[True, lz[1:] != lz[:-1]]] = -1
        smooth = (prev >= 0) & (np.abs(r - r[np.maximum(prev, 0)]) < 0.01 * r)
        az = np.arctan2(p[:, 1], p[:, 0])
        rows = {}
        for k in np.unique(lz):
            ii = np.nonzero(lz == k)[0]
            o = np.argsort(az[ii])
            rows[k] = (ii[o], az[ii][o])
        sel = np.nonzero(smooth)[0]
        sel = sel[rng.random(len(sel)) < a.keep]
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
        pp = b["pp"].numpy().astype(np.float64)
        T = b["T"].numpy()[0]
        with torch.no_grad():
            for q in a.posq:
                key = f"{q:g}"
                ctx = build_context({k_: v for k_, v in b.items()}, q, **kw)
                model(with_messages(with_feedback(ctx, fb, b, q, kw), model))
                mb = model.last_parts[0].cpu().numpy()
                cen = (np.round((p * 1000.0 + OFF_MM) / q) * q - OFF_MM) / 1000.0
                rd = np.linalg.norm(cen, axis=1)
                vpp = np.unique(np.round((pp * 1000.0 + OFF_MM) / q), axis=0)
                cpp = (vpp * q - OFF_MM) / 1000.0
                xpp = cpp @ T[:3, :3].T + T[:3, 3]
                rpp = np.linalg.norm(xpp, axis=1)
                tree = cKDTree(xpp)
                A = acc[key]
                for j, t in enumerate(sel):
                    r1 = rd[prev[t]]
                    Pc = cen[nbs[j]]
                    Pc = Pc[np.abs(np.linalg.norm(Pc, axis=1) - r1) < 0.03 * r1]
                    near = tree.query_ball_point(d[t] * r1, a.radius)
                    Pp = xpp[near]
                    Pp = Pp[np.abs(rpp[near] - r1) < 0.03 * r1] if len(near) else np.zeros((0, 3))
                    for kname, P in (("cur", Pc), ("prev", Pp), ("both", np.concatenate([Pc, Pp]))):
                        rh, rms = plane_cross(P, d[t])
                        A["e"][kname].append((r[t] - rh) * 1000.0)
                        A["rms"][kname].append(rms * 1000.0)
                    A["nprev"].append(len(Pp))
                A["delta"].append(q / np.abs(d[sel]).sum(1))
                A["mbits"].append(mb[sel])
                A["dist"].append(r[sel])
        print(Path(f).stem, len(sel), flush=True)
    out = {}
    for key, A in acc.items():
        delta, mb, dist = (np.concatenate(A[x]) for x in ["delta", "mbits", "dist"])
        nprev = np.array(A["nprev"])
        E = {k: np.array(A["e"][k]) for k in kinds}
        S = {k: np.array(A["rms"][k]) for k in kinds}
        ph = rng.random(len(mb))
        res = dict(points=int(len(mb)), median_prev_points=float(np.median(nprev)), kinds={})
        print(f"posQ {key}: {len(mb)} smooth returns; previous-scan points within {a.radius} m: median {np.median(nprev):.0f}")
        for k in kinds:
            ok = np.isfinite(E[k])
            ee, ss = E[k][ok], S[k][ok]
            best = None
            for sa in [0.5, 1.0, 1.5, 2.0, 3.0]:
                for sb in [2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]:
                    bb = cell_bits(ee, np.sqrt((sa * ss) ** 2 + sb ** 2), delta[ok], ph[ok]).mean()
                    if best is None or bb < best[0]:
                        best = (bb, sa, sb)
            lb = cell_bits(ee, np.sqrt((best[1] * ss) ** 2 + best[2] ** 2), delta[ok], ph[ok])
            mad = 1.4826 * np.median(np.abs(ee - np.median(ee)))
            row = dict(covered=float(ok.mean()), err_mad_mm=float(mad), bits=float(lb.mean()),
                       model_bits=float(mb[ok].mean()), sa=best[1], sb=best[2],
                       cheaper_share=float((lb < mb[ok]).mean()), by_dist={})
            for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 200)]:
                mm = (dist[ok] >= lo) & (dist[ok] < hi)
                if mm.sum() > 100:
                    row["by_dist"][f"{lo}-{hi}"] = dict(share=float(mm.mean()), bits=float(lb[mm].mean()),
                                                        model=float(mb[ok][mm].mean()),
                                                        mad=float(1.4826 * np.median(np.abs(ee[mm] - np.median(ee[mm])))))
            res["kinds"][k] = row
            print(f"  {k:>4}: plane on {ok.mean():.0%} of them, error MAD {mad:6.1f} mm, cost {lb.mean():.3f} bits vs the "
                  f"model's {mb[ok].mean():.3f} on the same points (sigma = {best[1]} rms + {best[2]} mm); cheaper on "
                  f"{row['cheaper_share']:.0%}")
            for kk, vv in row["by_dist"].items():
                print(f"        {kk:>6} m ({vv['share']:.0%}): {vv['bits']:.3f} vs model {vv['model']:.3f}, MAD {vv['mad']:.1f} mm")
        out[key] = res
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
