"""Relative poses between consecutive KITTI scans, estimated by the encoder with ICP on the original scans - the side
information (6 numbers per scan) of the inter lattice coder (EXP-0159 / 0162 / 0163) on sequences without ground-truth
poses (the test sequences 11-21; ADR-0014: inter results are reported separately from intra).

For each frame i (at the stride, i >= 1): multi-scale point-to-plane ICP (open3d) of scan i-1 (source) onto scan i
(target), voxel sizes 1.0 / 0.5 / 0.25 m, initialised with the previous estimate (constant velocity) when consecutive
frames are estimated, else identity. T maps the previous velodyne frame into this one (as pcc.lattice.data.rel_pose).
Saved to outputs/cache/est_relpose/<seq>.npz (idx, T, fitness, rmse). --check compares with the ground truth (00-10).

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/data/estimate_relposes.py --seqs 08 --stride 40 --check
  nice -n 19 env OMP_NUM_THREADS=1 python scripts/data/estimate_relposes.py --seqs 11 12 ... 21 --stride 10
  nice -n 19 env OMP_NUM_THREADS=1 python scripts/data/estimate_relposes.py --root data/kitti360_seq \
      --seqs k3_0003 k3_0007 k3_0010 --stride 10 --workers 3
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs" / "cache" / "est_relpose"


def load(path: str) -> o3d.geometry.PointCloud:
    xyz = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    r = np.linalg.norm(xyz, axis=1)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz[(r > 2.0) & (r < 80.0)])
    return pc


def icp(src: o3d.geometry.PointCloud, dst: o3d.geometry.PointCloud, init: np.ndarray):
    T = init.copy()
    res = None
    for vs in (1.0, 0.5, 0.25):
        s = src.voxel_down_sample(vs)
        d = dst.voxel_down_sample(vs)
        d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * vs, max_nn=30))
        res = o3d.pipelines.registration.registration_icp(
            s, d, 3 * vs, T, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40))
        T = res.transformation
    return T, res.fitness, res.inlier_rmse


def job(arg):
    seq, idxs, root = arg
    files = sorted((ROOT / root / "sequences" / seq / "velodyne").glob("*.bin"))
    out_T, out_f, out_r = [], [], []
    for i in idxs:
        init = np.eye(4)
        init[0, 3] = 0.0
        T, fit, rmse = icp(load(str(files[i - 1])), load(str(files[i])), init)
        out_T.append(T)
        out_f.append(fit)
        out_r.append(rmse)
    return seq, np.asarray(idxs), np.stack(out_T), np.asarray(out_f), np.asarray(out_r)


def gt_rel(seq: str, i: int) -> np.ndarray | None:
    from pcc.lattice.data import rel_pose
    return rel_pose(str(ROOT / "data/semantickitti/sequences" / seq / "velodyne" / f"{i:06d}.bin"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--check", action="store_true", help="compare with the ground-truth relative poses")
    ap.add_argument("--root", default="data/semantickitti",
                    help="dataset root with sequences/<seq>/velodyne (data/kitti360_seq: KITTI-360 in this layout)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seq in args.seqs:
        n = len(list((ROOT / args.root / "sequences" / seq / "velodyne").glob("*.bin")))
        idxs = [i for i in range(0, n, args.stride) if i >= 1]
        jobs.append((seq, idxs, args.root))
    with Pool(args.workers) as pool:
        for seq, idx, T, fit, rmse in pool.imap(job, jobs):
            tag = "_check" if args.check else ""
            np.savez(OUT / f"{seq}{tag}.npz", idx=idx, T=T, fitness=fit, rmse=rmse)
            msg = f"{seq}: {len(idx)} frames, fitness {fit.mean():.3f} (min {fit.min():.3f}), rmse {rmse.mean():.3f} m"
            if args.check:
                et, er = [], []
                for i, Ti in zip(idx, T):
                    G = gt_rel(seq, int(i))
                    if G is None:
                        continue
                    D = np.linalg.inv(G) @ Ti
                    et.append(np.linalg.norm(D[:3, 3]))
                    er.append(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))))
                et, er = np.asarray(et), np.asarray(er)
                msg += (f"; vs ground truth: translation median {100 * np.median(et):.1f} cm, 95% {100 * np.percentile(et, 95):.1f} cm, "
                        f"rotation median {np.median(er):.3f} deg, 95% {np.percentile(er, 95):.3f} deg")
            print(msg, flush=True)


if __name__ == "__main__":
    main()
