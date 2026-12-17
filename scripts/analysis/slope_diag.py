"""Diagnostic for HB-160 (2026-12-14, ANA-0022 section 5.4): the slope points (range change 1-10% from the laser's
previous return) gain least from both graph mechanisms and carry 20-29% of the bits. Are they predictable by a surface
fitted to their decoded graph neighbours, better than by the predictors the model already has (the previous return,
the LOCO-I median, the 3-point planes and the line of the physical hypotheses, HB-115)?

Per point of a few dev frames (08), along the target's predicted ray (the model's own, decodable):
  - the true depth s_true (diagnostic only),
  - the predictors from the decoded neighbours (voxel centres of the graph slots the model sees):
      copy   the previous return of the laser (L1), projected on the ray
      loco   the model's base prediction shat (median of L1, U, L1 + U - UL)
      line   the line through the two previous returns (L2 -> L1)   [a hypothesis the model has]
      plane3 the plane through (L1, U, UL)                          [a hypothesis the model has]
      planeLS a robust least-squares plane through the decoded slot neighbours nearest to L1 (Cauchy IRLS, 3 passes)
  - the geometry around the true point (PCA of its 32 nearest true points: linear / planar / scattered; oracle, only
    to say what the points are; biased towards linear by the ring pattern),
  - anyslot: the decoded slot neighbour whose depth on the ray is nearest the truth (oracle: is the right depth in
    the graph neighbourhood at all, where an anchored component could sit?),
  - the model's bits (range + lateral).
Reports, per point kind x geometry: the share of points and bits, and per predictor the median |error| and the share
within 2 / 5 cm along the ray, with "best of the model's" (min over copy, loco, line, plane3) vs planeLS.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" python scripts/analysis/slope_diag.py --run EXP-0213 --n 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context, undo_motion  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback  # noqa: E402

KINDS = ["smooth", "slope", "step", "first"]
GEOS = ["linear", "planar", "scattered"]
PRED = ["copy", "loco", "line", "plane3", "planeLS", "anyslot"]


def ray_plane(o, d, P0, nrm):
    den = (nrm * d).sum(1)
    s = (nrm * (P0 - o)).sum(1) / np.where(np.abs(den) > 1e-9, den, np.nan)
    s[np.abs(den) < 0.05 * np.linalg.norm(nrm, axis=1)] = np.nan       # grazing: no prediction
    return s


def irls_plane(P, w0, iters=3, c=0.02):
    """Robust plane per row: P (N, K, 3), w0 (N, K) validity weights. Returns (centroid, normal)."""
    w = w0.copy()
    for _ in range(iters):
        sw = w.sum(1, keepdims=True).clip(1e-9)
        cen = (P * w[..., None]).sum(1) / sw
        X = (P - cen[:, None, :]) * np.sqrt(w)[..., None]
        C = np.einsum("nki,nkj->nij", X, X)
        ev, evec = np.linalg.eigh(C)
        nrm = evec[:, :, 0]
        r = ((P - cen[:, None, :]) * nrm[:, None, :]).sum(2)
        w = w0 / (1.0 + (r / c) ** 2)
    return cen, nrm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0213")
    ap.add_argument("--seq", default="08")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--posq", type=float, default=16.0)
    ap.add_argument("--k", type=int, default=8, help="slot neighbours nearest to L1 for the LS plane")
    ap.add_argument("--row-key", default=None, choices=["nominal", "decoded"],
                    help="HB-170 (2026-12-18): place the rows-above windows by nominal / decoded azimuths (default: the "
                         "model's setting)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    assert cfg["data"]["train_seqs"] == "dev_train", "a dev model (ADR-0018)"
    model, kw = make_model(cfg["model"])
    if a.row_key:
        kw = dict(kw, row_key=a.row_key)
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", [a.seq], 1)]
    files = files[:: max(1, len(files) // a.n)][: a.n]
    ds = frames_for(files, kw)
    q = a.posq
    acc = {k: [] for k in ["kind", "geo", "bits"] + PRED + ["best_model"]}
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            ctx = build_context(b, q, **kw, return_internal=True)
            bits = model(with_feedback(ctx, fb, b, q, kw)).double().numpy()
            it = ctx["int"]
            o, d = it["o"].numpy(), it["d"].numpy()
            nb, ok = ctx["nb"].numpy(), ctx["ok"].numpy()
            p = b["p"]
            m = b["m"]
            qt = undo_motion(m, p).numpy()                                     # true points, sensor frame
            vox = torch.round((p * 1000.0 + OFF_MM) / q)
            qd = undo_motion(m, (vox * q - OFF_MM) / 1000.0).numpy()           # decoded voxel centres, sensor frame
            s_true = ((qt - o) * d).sum(1)
            N = len(p)
            laser = b["laser"].numpy()
            # kinds (as bit_breakdown.py)
            r = np.linalg.norm(p.numpy(), axis=1)
            prev_same = np.r_[False, laser[1:] == laser[:-1]]
            rel = np.full(N, np.inf)
            rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
            kind = np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2)))
            # geometry of the true surface (oracle, diagnostic only): PCA of the 16 nearest true points
            tree = cKDTree(qt)
            _, nn = tree.query(qt, k=32)
            X = qt[nn] - qt[nn].mean(1, keepdims=True)
            ev = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", X, X))[:, ::-1].clip(1e-12)   # l1 >= l2 >= l3
            lin, pla, sca = (ev[:, 0] - ev[:, 1]) / ev[:, 0], (ev[:, 1] - ev[:, 2]) / ev[:, 0], ev[:, 2] / ev[:, 0]
            geo = np.argmax(np.stack([lin, pla, sca], 1), 1)
            # predictors from the decoded slot neighbours
            P = qd[nb]                                                          # (N, slots, 3)
            sP = ((P - o[:, None, :]) * d[:, None, :]).sum(2)
            iL = np.where(ok[:, 0], 0, -1)                                     # slot 0 = previous return of the laser
            preds = {}
            preds["copy"] = np.where(ok[:, 0], sP[:, 0], np.nan)
            preds["loco"] = it["shat"].numpy()
            okL2 = ok[:, 0] & ok[:, 1]
            # line L2 -> L1 intersected with the ray: the point on the line nearest to the ray (2-D: along the laser)
            L1, L2 = P[:, 0], P[:, 1]
            u = L1 - L2
            # solve o + s d = L1 + t u in least squares
            A = np.stack([d, -u], 2)                                            # (N, 3, 2)
            rhs = L1 - o
            AtA = np.einsum("nij,nik->njk", A, A)
            Atb = np.einsum("nij,ni->nj", A, rhs)
            det = AtA[:, 0, 0] * AtA[:, 1, 1] - AtA[:, 0, 1] ** 2
            s_line = (AtA[:, 1, 1] * Atb[:, 0] - AtA[:, 0, 1] * Atb[:, 1]) / np.where(np.abs(det) > 1e-12, det, np.nan)
            preds["line"] = np.where(okL2, s_line, np.nan)
            # plane3 through (L1, U, UL): U = row-1 slot nearest in azimuth to the ray, UL = row-1 slot nearest to L1
            rows_cols = [j for j in range(nb.shape[1]) if j >= kw["prev"]]
            nrow1 = len(kw["rows_above"][0][1]) if kw["rows_above"] else 0
            r1 = np.array(rows_cols[:nrow1], dtype=np.int64)
            if len(r1):
                okr = ok[:, r1]
                thd = np.arctan2(qd[:, 1], qd[:, 0])
                tht = np.arctan2(d[:, 1], d[:, 0])
                dU = np.abs(np.angle(np.exp(1j * (thd[nb[:, r1]] - tht[:, None])))).copy()
                dU[~okr] = np.inf
                iU = dU.argmin(1)
                dUL = np.abs(np.angle(np.exp(1j * (thd[nb[:, r1]] - thd[nb[:, 0]][:, None])))).copy()
                dUL[~okr] = np.inf
                iUL = dUL.argmin(1)
                PU = P[np.arange(N), r1[iU]]
                PUL = P[np.arange(N), r1[iUL]]
                ok3 = ok[:, 0] & okr.any(1) & (r1[iU] != r1[iUL])
                nrm3 = np.cross(PU - L1, PUL - L1)
                preds["plane3"] = np.where(ok3, ray_plane(o, d, L1, nrm3), np.nan)
            else:
                preds["plane3"] = np.full(N, np.nan)
            # robust LS plane through the k valid slot neighbours nearest to L1
            dist = np.linalg.norm(P - L1[:, None, :], axis=2)
            dist[~ok] = np.inf
            sel = np.argsort(dist, 1)[:, : a.k]
            Pk = np.take_along_axis(P, sel[..., None], 1)
            wk = np.isfinite(np.take_along_axis(dist, sel, 1)).astype(np.float64)
            enough = (wk.sum(1) >= 4) & ok[:, 0]
            Pk = np.where(wk[..., None] > 0, Pk, L1[:, None, :])
            cen, nrm = irls_plane(Pk, wk)
            preds["planeLS"] = np.where(enough, ray_plane(o, d, cen, nrm), np.nan)
            err = {k: np.abs(v - s_true) for k, v in preds.items()}
            best = np.nanmin(np.stack([err[k] for k in ["copy", "loco", "line", "plane3"]], 1), 1)
            # anchor coverage: the decoded slot neighbour whose depth on the target ray is nearest the truth (oracle: is
            # the right depth anywhere in the graph neighbourhood, where an anchored component could sit?)
            es = np.abs(sP - s_true[:, None])
            es[~ok] = np.inf
            anyslot = es.min(1)
            anyslot[~np.isfinite(anyslot)] = np.nan
            err["anyslot"] = anyslot
            acc["kind"].append(kind)
            acc["geo"].append(geo)
            acc["bits"].append(bits)
            for k in PRED:
                acc[k].append(err[k])
            acc["best_model"].append(best)
            print(f"[{i + 1}/{len(ds)}] {Path(files[i]).stem}: {N} points", flush=True)
    cat = {k: np.concatenate(v) for k, v in acc.items()}
    tot_bits = cat["bits"].sum()
    out = {}
    print(f"\nposQ {q:g}, {len(cat['bits'])} points, {cat['bits'].mean():.3f} bits / point. Errors along the ray in mm "
          f"(median; share within 2 cm / 5 cm). 'best of model' = the oracle-best of copy / loco / line / plane3")
    for kc, kn in enumerate(KINDS[:3]):
        for gc, gn in enumerate(GEOS + ["all"]):
            msk = (cat["kind"] == kc) & ((cat["geo"] == gc) if gn != "all" else True)
            if msk.sum() < 100:
                continue
            row = dict(points=float(msk.mean()), bits=float(cat["bits"][msk].mean()),
                       bit_share=float(cat["bits"][msk].sum() / tot_bits))
            parts = []
            for k in PRED + ["best_model"]:
                e = cat[k][msk]
                fin = np.isfinite(e)
                e2 = e[fin] * 1000.0
                row[k] = dict(cover=float(fin.mean()), median_mm=float(np.median(e2)) if len(e2) else None,
                              within2=float((e2 < 20).mean()) if len(e2) else None,
                              within5=float((e2 < 50).mean()) if len(e2) else None)
                parts.append(f"{k} {np.median(e2):.0f} ({100 * (e2 < 20).mean():.0f}/{100 * (e2 < 50).mean():.0f}%"
                             f"{'' if fin.mean() > 0.99 else f', cover {100 * fin.mean():.0f}%'})")
            out[f"{kn}/{gn}"] = row
            print(f"{kn:7s}/{gn:9s} points {100 * row['points']:5.1f}%  bits {row['bits']:5.2f}  "
                  f"share {100 * row['bit_share']:5.1f}% | " + "; ".join(parts))
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
