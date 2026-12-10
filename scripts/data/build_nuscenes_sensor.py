"""Sensor side information of nuScenes LIDAR_TOP keyframes (ADR-0016, 2026-12-10): per scan, the motion m (6) and the
32 laser cones (a, c) fitted on the scene points (ego roof box excluded) with explicit times (firing index, reference at
the sweep end), the firings per ring and the fit residual. Cached per split in outputs/cache/nuscenes_sensor/<split>.npz
(file names relative to data/nuscenes).

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/data/build_nuscenes_sensor.py --splits val test train
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from pcc.data import nuscenes
from pcc.lattice.sensor import cone_residual, fit_sensor_times, undo_motion

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "cache" / "nuscenes_sensor"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    root = REPO / "data" / "nuscenes"
    for split in args.splits:
        sroot = REPO / "data" / ("nuscenes_test" if split == "test" else "nuscenes")
        files = nuscenes.split_files(sroot, split, keyframes_only=True, stride=args.stride)
        rel, M, A, C, NF, NP, RES = [], [], [], [], [], [], []
        t0 = time.time()
        for i, f in enumerate(files):
            xyz, ring, firing = nuscenes.read_scan(f)
            nf = nuscenes.firings_per_ring(f)
            t = firing / nf - 1.0
            m, a, c = fit_sensor_times(xyz, ring, t, nuscenes.N_RINGS)
            res = np.abs(cone_residual(undo_motion(m, xyz, t), ring, a, c))
            rel.append(str(Path(f).relative_to(sroot)))
            M.append(m)
            A.append(a)
            C.append(c)
            NF.append(nf)
            NP.append(len(xyz))
            RES.append(float(np.median(res)))
            if (i + 1) % 500 == 0 or i == len(files) - 1:
                print(f"[{split}] {i + 1}/{len(files)} {time.time() - t0:.0f} s, residual median of medians "
                      f"{np.median(RES) * 1e3:.4f} mrad", flush=True)
        np.savez_compressed(OUT / f"{split}.npz", files=np.array(rel), m=np.array(M), a=np.array(A), c=np.array(C),
                            n_firings=np.array(NF), n_points=np.array(NP), residual=np.array(RES))


if __name__ == "__main__":
    main()
