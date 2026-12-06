"""ANA-0010: G-PCC (tmc3 v23, octree) with and without angular coding on KITTI, using the fitted sensor model
(TMC13 conventions: lasersTheta = tan(elevation) ascending, laser line z = r tan(theta) - zL, head in input
coordinates). Points as benchmarked (motion-compensated) and, as a diagnostic, with KITTI's motion compensation
undone (a different point cloud: shows what the static-sensor model of G-PCC needs).

  python scripts/analysis/gpcc_angular_kitti.py --frames 10 --stride 400 --out outputs/runs/ANA-0010/gpcc_angular.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.sensor import fit_sensor, lasers_from_order, tproxy, undo_motion  # noqa: E402

TMC3 = ROOT / "outputs/tools/tmc3"
CFG = ROOT / "third_party/ELiCv1/third_party/gpcc.cfg"


def run(ply, n, extra, q, td):
    out = os.path.join(td, "o.bin")
    r = subprocess.run([str(TMC3), "--mode=0", f"--config={CFG}", *extra, f"--uncompressedDataPath={ply}",
                        f"--compressedStreamPath={out}", f"--positionQuantizationScale={1.0 / q}"], capture_output=True, text=True)
    return os.path.getsize(out) * 8 / n if r.returncode == 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[::args.stride][: args.frames]
    (ROOT / "outputs/tmp").mkdir(parents=True, exist_ok=True)
    rows = []
    H = float(lidar.SENSOR_OFFSET_MM)
    for f in files:
        p = lidar.read_points(str(f)).astype(np.float64)
        m, a, c = fit_sensor(p, lasers_from_order(p), sub=24)
        order = np.argsort(a)
        ang = ["--angularEnabled=1", f"--lidarHeadPosition={H},{H},{H}", "--numLasers=64",
               "--lasersTheta=" + ",".join(f"{v:.6f}" for v in a[order]),
               "--lasersZ=" + ",".join(f"{-v * 1000:.4f}" for v in c[order]),
               "--lasersNumPhiPerTurn=" + ",".join(["4000"] * 64), "--planarEnabled=1", "--planarBufferDisabled=1"]
        for label, pts in [("file", p), ("motion_undone", undo_motion(m, p, tproxy(np.arctan2(p[:, 1], p[:, 0]))))]:
            with tempfile.TemporaryDirectory(dir=ROOT / "outputs/tmp") as td:
                xyz = pts * 1000.0 + lidar.SENSOR_OFFSET_MM
                ply = os.path.join(td, "in.ply")
                with open(ply, "w") as fh:
                    fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
                    np.savetxt(fh, xyz, fmt="%.3f")
                for q in args.posq:
                    rows.append(dict(frame=f.stem, points=label, posq=q, off=run(ply, len(xyz), [], q, td),
                                     angular=run(ply, len(xyz), ang, q, td)))
                    print(rows[-1], flush=True)
    summ = {}
    for label in ["file", "motion_undone"]:
        for q in args.posq:
            r = [x for x in rows if x["points"] == label and x["posq"] == q]
            off, ang = float(np.mean([x["off"] for x in r])), float(np.mean([x["angular"] for x in r]))
            summ[f"{label}_q{q:g}"] = dict(off=off, angular=ang, change=(ang / off - 1) * 100)
            print(f"{label} posQ {q:g}: off {off:.3f} angular {ang:.3f} ({(ang / off - 1) * 100:+.1f}%)", flush=True)
    if args.out:
        (ROOT / args.out).write_text(json.dumps(dict(rows=rows, summary=summ), indent=1))


if __name__ == "__main__":
    main()
