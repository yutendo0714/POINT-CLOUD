"""KITTI-360 raw scans in the KITTI odometry layout (2026-12-15), so that the lattice / octree tools read them as they
read SemanticKITTI: /dpl/kitti360/kitti_layout/sequences/k3_<drive>/velodyne/<6 digits>.bin -> symlinks to
/dpl/kitti360/data_3d_raw/2013_05_28_drive_<drive>_sync/velodyne_points/data/<10 digits>.bin (the frames are numbered
from 0 without gaps). The repo links the layout as data/kitti360_seq. Independent final confirmation only (ADR-0018).

  python scripts/data/kitti360_layout.py --drives 0003 0007 0010
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

SRC = Path("/dpl/kitti360/data_3d_raw")
DST = Path("/dpl/kitti360/kitti_layout/sequences")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drives", nargs="+", default=["0003", "0007", "0010"])
    a = ap.parse_args()
    for d in a.drives:
        src = SRC / f"2013_05_28_drive_{d}_sync" / "velodyne_points" / "data"
        files = sorted(src.glob("*.bin"))
        idx = [int(f.stem) for f in files]
        assert idx == list(range(len(files))), f"{d}: frame numbers are not 0..N-1"
        out = DST / f"k3_{d}" / "velodyne"
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            link = out / f"{int(f.stem):06d}.bin"
            if not link.is_symlink():
                os.symlink(f, link)
        print(d, len(files), "frames ->", out)


if __name__ == "__main__":
    main()
