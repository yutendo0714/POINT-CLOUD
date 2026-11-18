"""Compare Cartesian kNN vs (anisotropic) angular kNN neighbourhoods on nuScenes.

Usage: python scripts/analysis/angular_knn.py data/lidar_samples/mmdet3d_demo/nusc_lidar_top.pcd.bin

Angular space: (azimuth, elevation * s). nuScenes HDL-32E has ~0.33 deg azimuth
steps and ~1.33 deg beam spacing, so s = 0.25 makes along-ring and cross-ring
steps roughly equidistant (range-image-like 2D neighbourhood, but computed from
coordinates only, no ring index needed at the decoder).
"""
import sys
import numpy as np
from scipy.spatial import cKDTree


def report(tag, idx, ring, rng):
    nb = idx[:, 1:]
    dring = np.abs(ring[nb] - ring[:, None])
    drng = np.abs(rng[nb] - rng[:, None])
    print(f"{tag:28s} same-ring {100*(dring==0).mean():5.1f}%  adj-ring(|d|=1) "
          f"{100*(dring==1).mean():5.1f}%  far-ring(|d|>=2) {100*(dring>=2).mean():5.1f}%  "
          f"|drange|>1m {100*(drng>1.0).mean():5.1f}%  >3m {100*(drng>3.0).mean():5.1f}%")


def main():
    a = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, 5).astype(np.float64)
    xyz, ring = a[:, :3], a[:, 4].astype(np.int64)
    rng = np.linalg.norm(xyz, axis=1)
    keep = rng > 1.5  # drop ego-vehicle returns
    xyz, ring, rng = xyz[keep], ring[keep], rng[keep]
    az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    el = np.degrees(np.arcsin(xyz[:, 2] / rng))
    k = 9
    _, idx_c = cKDTree(xyz).query(xyz, k=k)
    report("Cartesian kNN (k=8)", idx_c, ring, rng)
    for s in (1.0, 0.25):
        ang = np.stack([az, el * s], axis=1)
        # wrap-around in azimuth handled approximately by duplicating is skipped (edge effect tiny)
        _, idx_a = cKDTree(ang).query(ang, k=k)
        report(f"angular kNN (k=8, el*{s})", idx_a, ring, rng)


if __name__ == "__main__":
    main()
