"""How does neighbour reach scale when LiDAR rings are removed (32 -> 16 -> 8)?

Usage: python scripts/analysis/ring_downsample.py data/lidar_samples/mmdet3d_demo/nusc_lidar_top.pcd.bin

For each depth and ring count we report, per occupied voxel:
  - iso9: no other occupied voxel within Chebyshev radius 4 (~ reach of a
          deformable kernel confined to an 8^3 block)
  - inblk8: fraction of its 8 Euclidean nearest neighbours that lie in the
          same aligned 8x8x8 block (what a block-confined sampler can reach)
  - d8 median / p90: distance (voxels) to the 8th nearest occupied voxel
  - xring: median distance (voxels) to the nearest voxel of another ring
"""
import sys
import numpy as np
from scipy.spatial import cKDTree

BASE_MM = 4.0


def main():
    a = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, 5)
    xyz, ring = a[:, :3].astype(np.float64), a[:, 4].astype(np.int64)
    q_all = np.floor(xyz * 1000.0 / BASE_MM).astype(np.int64)
    q_all -= q_all.min(axis=0)
    print("rings depth vox[mm]  N_occ  iso3^3  iso9^3  inblk8(of 8-NN)  d8nn med/p90  xring_med[vox]")
    for step in (1, 2, 4):  # keep every step-th ring: 32, 16, 8 rings
        keep = (ring % step) == 0
        q, rg = q_all[keep], ring[keep]
        for d in (15, 14, 13, 12, 11):
            shift = 16 - d
            vq = q >> shift
            v, first = np.unique(vq, axis=0, return_index=True)
            vr = rg[first]  # representative ring of each voxel
            tree = cKDTree(v)
            c1 = tree.query_ball_point(v, r=1, p=np.inf, return_length=True) - 1
            c4 = tree.query_ball_point(v, r=4, p=np.inf, return_length=True) - 1
            dist, idx = tree.query(v, k=9)
            nb = idx[:, 1:]
            inblk = np.all((v[nb] >> 3) == (v[:, None, :] >> 3), axis=2).mean()
            # nearest voxel belonging to a different ring
            dx = np.full(len(v), np.inf)
            for r in np.unique(vr):
                m = vr == r
                if (~m).sum() == 0:
                    continue
                t_o = cKDTree(v[~m])
                dd, _ = t_o.query(v[m], k=1)
                dx[m] = dd
            print(f"{32//step:5d} {d:5d} {BASE_MM*2**shift:7.0f} {len(v):6d}  "
                  f"{100*(c1==0).mean():5.1f}%  {100*(c4==0).mean():5.1f}%     "
                  f"{100*inblk:5.1f}%         {np.median(dist[:,8]):6.1f}/{np.percentile(dist[:,8],90):6.1f}"
                  f"     {np.median(dx):6.1f}")
        print()


if __name__ == "__main__":
    main()
