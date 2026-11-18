"""Per-level neighbourhood sparsity statistics for LiDAR frames.

Usage: python scripts/analysis/sparsity_stats.py data/lidar_samples/mmdet3d_demo/kitti_000008.bin data/lidar_samples/mmdet3d_demo/nusc_lidar_top.pcd.bin

Coordinates are quantised to a base voxel of 4 mm ("16-bit" setting used by
ELiC/ELiCv2 with posQ=4 on 1 mm data), then coarsened by dropping LSBs.
For each depth d (voxel size 4mm * 2^(16-d)) and each occupied voxel we report
what a context model at that depth can see.
"""
import sys
import numpy as np
from scipy.spatial import cKDTree

BASE_MM = 4.0


def load(path, ncol):
    a = np.fromfile(path, dtype=np.float32).reshape(-1, ncol)
    return a


def quantise(xyz_m):
    q = np.floor(xyz_m * 1000.0 / BASE_MM).astype(np.int64)
    q -= q.min(axis=0)
    return q


def level_stats(q, name):
    print(f"\n=== {name}: {len(q)} points, base voxel {BASE_MM} mm, "
          f"bit-depth needed {int(np.ceil(np.log2(q.max() + 1)))} ===")
    hdr = ("depth vox[mm]  N_occ  iso3^3  iso5^3  iso9^3  aligned8^3_alone  "
           "d1nn(med/p90)  d8nn(med/p90)  d16nn(med/p90)  1child%  H0[bit/node]  bits_share%")
    print(hdr)
    rows = []
    total_bits = 0.0
    for d in range(16, 7, -1):
        shift = 16 - d
        v = np.unique(q >> shift, axis=0)
        n = len(v)
        tree = cKDTree(v)
        # Chebyshev-radius neighbour counts (excluding self)
        c1 = tree.query_ball_point(v, r=1, p=np.inf, return_length=True) - 1
        c2 = tree.query_ball_point(v, r=2, p=np.inf, return_length=True) - 1
        c4 = tree.query_ball_point(v, r=4, p=np.inf, return_length=True) - 1
        # aligned 8x8x8 block: is the voxel alone in its block?
        blk = v >> 3
        _, inv, cnt = np.unique(blk, axis=0, return_inverse=True, return_counts=True)
        alone8 = (cnt[inv.ravel()] == 1).mean()
        # kNN euclidean distances in voxel units
        kmax = min(17, n)
        dist, _ = tree.query(v, k=kmax)
        d1, d8, d16 = dist[:, 1], dist[:, min(8, kmax - 1)], dist[:, min(16, kmax - 1)]
        # occupancy code of this depth's voxels (children at depth d+1)
        if d < 16:
            ch = np.unique(q >> (shift - 1), axis=0)
            par = ch >> 1
            octant = ((ch[:, 0] & 1) << 2) | ((ch[:, 1] & 1) << 1) | (ch[:, 2] & 1)
            # build 8-bit codes per parent
            _, pinv = np.unique(par, axis=0, return_inverse=True)
            pinv = pinv.ravel()
            codes = np.zeros(pinv.max() + 1, dtype=np.int64)
            np.bitwise_or.at(codes, pinv, 1 << octant)
            popc = np.array([bin(c).count("1") for c in codes])
            one_child = (popc == 1).mean() * 100
            hist = np.bincount(codes, minlength=256).astype(float)
            p = hist[hist > 0] / hist.sum()
            h0 = -(p * np.log2(p)).sum()
            bits = h0 * len(codes)
        else:
            one_child, h0, bits = float("nan"), float("nan"), 0.0
        total_bits += bits
        rows.append((d, BASE_MM * 2 ** shift, n, (c1 == 0).mean(), (c2 == 0).mean(),
                     (c4 == 0).mean(), alone8, np.median(d1), np.percentile(d1, 90),
                     np.median(d8), np.percentile(d8, 90), np.median(d16),
                     np.percentile(d16, 90), one_child, h0, bits))
    for r in rows:
        share = 100 * r[15] / total_bits if total_bits > 0 else float("nan")
        print(f"{r[0]:5d} {r[1]:7.0f} {r[2]:6d}  {100*r[3]:5.1f}%  {100*r[4]:5.1f}%  "
              f"{100*r[5]:5.1f}%      {100*r[6]:5.1f}%        "
              f"{r[7]:5.1f}/{r[8]:6.1f}   {r[9]:6.1f}/{r[10]:6.1f}   {r[11]:6.1f}/{r[12]:6.1f}"
              f"     {r[13]:5.1f}     {r[14]:5.2f}       {share:5.1f}")
    print(f"zero-order total (depth 8..15 codes): {total_bits/len(q):.2f} bpp "
          "(upper-bound-ish proxy, learned codecs are far lower)")


def ring_stats(xyz, ring, name):
    """How often Cartesian kNN neighbours lie on the same laser ring."""
    tree = cKDTree(xyz)
    dist, idx = tree.query(xyz, k=9)
    same = (ring[idx[:, 1:]] == ring[:, None])
    print(f"\n=== {name}: ring structure (point level, metres) ===")
    for k in (1, 4, 8):
        print(f"  fraction of the {k} nearest neighbours on the same ring: "
              f"{same[:, :k].mean()*100:5.1f}%")
    # nearest same-ring vs nearest other-ring distance
    d_same = np.full(len(xyz), np.inf)
    d_other = np.full(len(xyz), np.inf)
    for r in np.unique(ring):
        m = ring == r
        t_same = cKDTree(xyz[m])
        t_other = cKDTree(xyz[~m])
        ds, _ = t_same.query(xyz[m], k=2)
        do, _ = t_other.query(xyz[m], k=1)
        d_same[m] = ds[:, 1]
        d_other[m] = do
    rng = np.linalg.norm(xyz[:, :2], axis=1)
    for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 200)):
        m = (rng >= lo) & (rng < hi)
        if m.sum() == 0:
            continue
        print(f"  range {lo:3d}-{hi:3d} m (n={m.sum():5d}): nearest same-ring "
              f"{np.median(d_same[m])*100:6.1f} cm, nearest other-ring "
              f"{np.median(d_other[m])*100:6.1f} cm (medians)")


def main():
    kitti = load(sys.argv[1], 4)
    nusc = load(sys.argv[2], 5)
    level_stats(quantise(kitti[:, :3]), "KITTI 000008 (camera-FOV reduced scan, HDL-64E)")
    level_stats(quantise(nusc[:, :3]), "nuScenes LIDAR_TOP (full sweep, HDL-32E)")
    ring_stats(nusc[:, :3].astype(np.float64), nusc[:, 4].astype(np.int64),
               "nuScenes LIDAR_TOP")


if __name__ == "__main__":
    main()
