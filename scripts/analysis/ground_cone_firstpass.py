"""HB-215 first pass (2026-12-22): how much of the hybrid's octree part is ground, and how well the acquisition graph's
nodes placed on a ground plane predict its voxels (CPU, geometry only, no model).

The hybrid's octree part (the lasers >= L) holds 53% of F2's real bytes at posQ 64 (27% at 32). Its context has the
laser cones (each child's height relative to the two nearest cones): a return of laser k lies on the cone
z = a_k rho + c_k (sensor frame, motion undone), a surface. On the ground, the cone meets a second surface, the ground
plane, so the return at azimuth phi sits on a curve - the cone / plane intersection fixes its range. Here, per frame:
  * a ground plane z = g0 + gx x + gy y fitted by RANSAC + least squares on the octree part's points within 3-30 m
    (sensor frame; side information of 3 numbers, or fitted on the decoded coarse levels);
  * ground points: |z - plane| < 0.10 m;
  * for each ground point the prediction: its laser's cone intersected with the plane along its azimuth (the range
    rho solving a_k rho + c_k = g0 + rho (gx cos phi + gy sin phi)), mapped back with the point's motion, voxelised at
    posQ; the distance (Chebyshev, voxels) to the point's own voxel;
  * the same for the cone alone (the point's true range with the cone's z) - what the octree's cone cue already tells.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/ground_cone_firstpass.py --split 24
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
from pcc.lattice.context import rot_apply, tproxy, undo_motion  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import frames_for, load_config, make_model  # noqa: E402


def ransac_plane(q: np.ndarray, rng, iters: int = 300, tol: float = 0.08):
    """z = g0 + gx x + gy y: RANSAC on 3-point samples, then least squares on the inliers."""
    best = None
    n = len(q)
    for _ in range(iters):
        s = q[rng.choice(n, 3, replace=False)]
        A = np.c_[np.ones(3), s[:, 0], s[:, 1]]
        try:
            g = np.linalg.solve(A, s[:, 2])
        except np.linalg.LinAlgError:
            continue
        if abs(g[1]) > 0.2 or abs(g[2]) > 0.2:                  # not a road-like slope
            continue
        inl = np.abs(q[:, 2] - (g[0] + g[1] * q[:, 0] + g[2] * q[:, 1])) < tol
        if best is None or inl.sum() > best[1].sum():
            best = (g, inl)
    g, inl = best
    A = np.c_[np.ones(inl.sum()), q[inl, 0], q[inl, 1]]
    g = np.linalg.lstsq(A, q[inl, 2], rcond=None)[0]
    return g


def vox(p: np.ndarray, posq: float) -> np.ndarray:
    return np.round((p * 1000.0 + OFF_MM) / posq).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0254")
    ap.add_argument("--split", type=int, default=24, help="the octree part: lasers >= split")
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[32.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-HB215/ground_cone_firstpass.json")
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    _, kw = make_model(cfg["model"])
    from pcc.data import lidar
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)]
    rng = np.random.default_rng(0)
    acc = {f"{q:g}": dict(n_part=0, n_ground=0, plane_d0=0, plane_d1=0, cone_d0=0, cone_d1=0,
                          vox_part=0, vox_ground=0, vox_plane_hit=0) for q in a.posq}
    bands = {}
    for f in files:
        b = collate([frames_for([f], kw)[0]])
        lz = b["laser"].numpy()
        keep = lz >= a.split
        if keep.sum() < 100:
            continue
        p = b["p"][keep]
        m = b["m"][keep]
        q = undo_motion(m, p).numpy()                               # sensor frame
        k = lz[keep]
        ak, ck = b["a"][keep].numpy(), b["c"][keep].numpy()
        rho = np.hypot(q[:, 0], q[:, 1])
        sel = (rho > 3) & (rho < 30)
        g = ransac_plane(q[sel], rng)
        dz = q[:, 2] - (g[0] + g[1] * q[:, 0] + g[2] * q[:, 1])
        ground = np.abs(dz) < 0.10
        phi = np.arctan2(q[:, 1], q[:, 0])
        cs, sn = np.cos(phi), np.sin(phi)
        den = ak - (g[1] * cs + g[2] * sn)                             # a rho + c = g0 + rho (gx cos + gy sin)
        rho_hat = (g[0] - ck) / np.where(np.abs(den) > 1e-6, den, np.nan)
        ok = ground & np.isfinite(rho_hat) & (rho_hat > 0.5) & (rho_hat < 120)
        qh = np.stack([rho_hat * cs, rho_hat * sn, ak * rho_hat + ck], 1)           # sensor frame prediction
        qc = np.stack([q[:, 0], q[:, 1], ak * rho + ck], 1)                           # the cone alone (true range)
        # back to the file frame with each point's own motion (the point's time from its azimuth)
        t = tproxy(torch.atan2(p[:, 1], p[:, 0]).double())[:, None]
        def fwd(x):
            xt = torch.from_numpy(np.nan_to_num(x))
            return (rot_apply(t * m[:, 3:6].double(), xt) + t * m[:, 0:3].double()).numpy()
        ph, pc = fwd(qh), fwd(qc)
        for qq in a.posq:
            key = f"{qq:g}"
            v, vh, vc = vox(p.numpy(), qq), vox(ph, qq), vox(pc, qq)
            dh = np.abs(vh - v).max(1)
            dc = np.abs(vc - v).max(1)
            A = acc[key]
            A["n_part"] += int(keep.sum())
            A["n_ground"] += int(ground.sum())
            A["plane_d0"] += int((ok & (dh == 0)).sum())
            A["plane_d1"] += int((ok & (dh <= 1)).sum())
            A["cone_d0"] += int((ground & (dc == 0)).sum())
            A["cone_d1"] += int((ground & (dc <= 1)).sum())
            uv = np.unique(v, axis=0)
            A["vox_part"] += len(uv)
            ug = np.unique(v[ground], axis=0)
            A["vox_ground"] += len(ug)
            hit = np.unique(vh[ok], axis=0)
            # the ground voxels that some prediction lands in exactly (a curve per laser covers them)
            s1 = {tuple(x) for x in ug}
            A["vox_plane_hit"] += sum(tuple(x) in s1 for x in hit)
            # by range band (ground points, posQ)
            for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 200)]:
                mm = ground & (rho >= lo) & (rho < hi)
                d = bands.setdefault(f"{key}:{lo}-{hi}", dict(n=0, d0=0, d1=0))
                d["n"] += int(mm.sum())
                d["d0"] += int((mm & ok & (dh == 0)).sum())
                d["d1"] += int((mm & ok & (dh <= 1)).sum())
        print(f"{Path(f).stem}: part {keep.sum()} pts, ground {ground.mean():.1%}, plane {g.round(4).tolist()}",
              flush=True)
    out = {}
    for key, A in acc.items():
        n, ng = A["n_part"], A["n_ground"]
        out[key] = dict(A, ground_share=ng / n, plane_exact=A["plane_d0"] / ng, plane_within1=A["plane_d1"] / ng,
                        cone_exact=A["cone_d0"] / ng, cone_within1=A["cone_d1"] / ng,
                        pts_per_vox=n / A["vox_part"], ground_vox_share=A["vox_ground"] / A["vox_part"])
        print(f"posQ {key}: octree part {n} pts ({out[key]['pts_per_vox']:.2f} per voxel), ground {ng / n:.1%} of the "
              f"points / {out[key]['ground_vox_share']:.1%} of the voxels; cone x plane predicts the ground point's "
              f"voxel exactly {out[key]['plane_exact']:.1%}, within 1 {out[key]['plane_within1']:.1%}")
    for kk, d in bands.items():
        if d["n"]:
            print(f"  {kk} m: {d['n']} ground pts, exact {d['d0'] / d['n']:.1%}, within 1 {d['d1'] / d['n']:.1%}")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(dict(split=a.split, rates=out, bands=bands), indent=1))


if __name__ == "__main__":
    main()
