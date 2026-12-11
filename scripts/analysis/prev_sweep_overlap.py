"""HB-154 first pass (2026-12-11): how much does the previous scan tell about the current one - KITTI (the previous
scan, 0.1 s earlier, ground-truth relative pose) vs nuScenes (the previous sweep, 0.05 s earlier, encoder-side ICP).

Per frame: the nearest-neighbour distance of the current points to the previous scan (aligned / not aligned), the
current scan's own point spacing (for scale), and the voxel-occupancy overlap at three voxel sizes (recall: the share
of the current occupied voxels that the previous scan occupies; precision: the share of the previous occupied voxels
that are occupied now). CPU only: run with nice and thread limits.

  nice -n 19 env OMP_NUM_THREADS=2 python scripts/analysis/prev_sweep_overlap.py --frames 24
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "data"))
from estimate_relposes import icp  # noqa: E402

from pcc.data import lidar, nuscenes  # noqa: E402
from pcc.lattice.data import rel_pose  # noqa: E402

VOXELS = (0.1, 0.2, 0.4)


def pc_of(xyz: np.ndarray) -> o3d.geometry.PointCloud:
    r = np.linalg.norm(xyz, axis=1)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz[(r > 2.0) & (r < 80.0)])
    return pc


def overlap(cur: np.ndarray, prev: np.ndarray, vs: float) -> tuple[float, float]:
    a = {tuple(v) for v in np.floor(cur / vs).astype(np.int64)}
    b = {tuple(v) for v in np.floor(prev / vs).astype(np.int64)}
    both = len(a & b)
    return both / len(a), both / len(b)


def stats(cur: np.ndarray, prev: np.ndarray, T: np.ndarray) -> dict:
    x = prev @ T[:3, :3].T + T[:3, 3]
    out = {}
    for name, p in (("aligned", x), ("identity", prev)):
        d, _ = cKDTree(p).query(cur, k=1, workers=2)
        out[f"nn_{name}_mm"] = float(np.median(d) * 1000)
        for vs in VOXELS:
            r, pr = overlap(cur, p, vs)
            out[f"recall_{name}_{vs}"] = r
            out[f"precision_{name}_{vs}"] = pr
    d, _ = cKDTree(cur).query(cur, k=2, workers=2)
    out["self_spacing_mm"] = float(np.median(d[:, 1]) * 1000)
    out["motion_m"] = float(np.linalg.norm(T[:3, 3]))
    return out


def kitti_pairs(n: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
    out = []
    for i in np.linspace(1, len(files) - 1, n).astype(int):
        T = rel_pose(str(files[i]))
        out.append((lidar.read_points(str(files[i])).astype(np.float64),
                    lidar.read_points(str(files[i - 1])).astype(np.float64), T))
    return out


def nusc_pairs(n: int) -> tuple[list, int]:
    sw_dir = ROOT / "data/nuscenes/sweeps/LIDAR_TOP"
    by_log: dict[str, list] = {}
    for p in sorted(q.name for q in sw_dir.iterdir()):
        log, ts = p.split("__LIDAR_TOP__")
        by_log.setdefault(log, []).append((int(ts.split(".")[0]), p))
    files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 1)
    files = [files[i] for i in np.linspace(0, len(files) - 1, n).astype(int)]
    out, no_prev = [], 0
    for f in files:
        log, ts = Path(f).name.split("__LIDAR_TOP__")
        ts = int(ts.split(".")[0])
        lst = by_log.get(log, [])
        j = bisect.bisect_left(lst, (ts, "")) - 1
        if j < 0 or ts - lst[j][0] > 100_000:
            no_prev += 1
            continue
        prev = lidar.read_points(str(sw_dir / lst[j][1])).astype(np.float64)
        cur = lidar.read_points(f).astype(np.float64)
        T, _, _ = icp(pc_of(prev), pc_of(cur), np.eye(4))
        out.append((cur, prev, T))
    return out, no_prev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--out", default=str(ROOT / "outputs/analysis/prev_sweep_overlap.json"))
    a = ap.parse_args()
    res = {}
    nusc, no_prev = nusc_pairs(a.frames)
    for name, pairs in (("kitti_08", kitti_pairs(a.frames)), ("nuscenes_val", nusc)):
        rows = [stats(c, p, T) for c, p, T in pairs]
        res[name] = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
        res[name]["frames"] = len(rows)
    res["nuscenes_val"]["no_prev_within_0.1s"] = no_prev
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    keys = list(res["kitti_08"].keys())
    print(f"{'(medians over frames)':28s} {'KITTI 08':>10s} {'nuScenes val':>13s}")
    for k in keys:
        print(f"{k:28s} {res['kitti_08'][k]:10.3f} {res['nuscenes_val'][k]:13.3f}")
    print("nuScenes keyframes without a previous sweep within 0.1 s:", no_prev)


if __name__ == "__main__":
    main()
