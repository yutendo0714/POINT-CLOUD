"""G-PCC predictive geometry with angular coding (TMC13 v23, the standard's tool for spinning LiDAR) on SemanticKITTI,
lossless at our posQ grid (ADR-0014 addendum: the classical baseline of the lattice coder's family).

Input: scan (m) -> mm + 131072 offset -> voxel indices round(. / posQ) (duplicates merged), coded at unit scale
(tmc3's own positionQuantizationScale broke the angular model: 18 bpp at posQ 64, 2026-12-08). Angular parameters
from the per-frame laser cones (outputs/cache/kitti_sensor, scripts/lattice/fit_sensor_cache.py), in voxel units,
lasers sorted by elevation (ascending, as MPEG's Ford tables): theta_k = atan(a_k) (radians, as lasersTheta expects),
lasersZ = c_k / posQ (mm -> voxels) relative to the head at the sensor origin (131072 / posQ per axis), 2,000 samples
per turn per laser on the 0.09-deg grid (4,000; 2,000 = the measured firing step 0.18 deg was 2% worse), predGeomSort = 2 (azimuth),
positionAzimuthSpeed = 2^24 / 4000 = 4194 with positionAzimuthScaleLog2 = 12 (as MPEG's Ford predgeom CTC), sortInputByAzimuth = 1, attributes disabled. The laser table is in the bitstream (counted).
Each frame is decoded and the decoded voxel set is compared with the quantised input (lossless check).
Modes (--modes): pred = predictive geometry with angular coding (above); oct = octree with ELiC's gpcc.cfg (planar, IDCM,
no angular; same numbers as EXP-0010's positionQuantizationScale route); octang = the same octree with angular coding
(the laser table above added to gpcc.cfg). A trailing digit sets inferredDirectCodingMode (gpcc.cfg has 3): oct1, oct0,
octang0 (2026-12-09: on 08 / 000000 at posQ 16, IDCM 3 cost 9% more than IDCM 0 / 1, and angular IDCM 24% more).

  python scripts/eval/gpcc_predgeom.py --exp-id EXP-0168 --seqs 08 --stride 400 --frames 10 --posq 4 16 64
  python scripts/eval/gpcc_predgeom.py --exp-id EXP-0168 --seqs test --stride 50 --posq 4 8 16 32 64 --modes pred octang
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.data.lidar import resolve_seqs  # noqa: E402  (not pcc.engine.train: it needs a GPU at import)

TMC3 = ROOT / "outputs" / "tools" / "tmc3"
CACHE = ROOT / "outputs" / "cache" / "kitti_sensor"
CFG = ROOT / "third_party" / "ELiCv1" / "third_party" / "gpcc.cfg"
PHI = 4000


def read_ply_xyz(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        n, binary = 0, False
        while True:
            line = f.readline()
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            if line.startswith(b"format binary"):
                binary = True
            if line.startswith(b"end_header"):
                break
        if binary:
            raise ValueError("binary ply not handled")
        return np.loadtxt(f, max_rows=n, usecols=(0, 1, 2)).reshape(-1, 3)


def angular_args(theta, lz, head):
    return ["--angularEnabled=1", f"--numLasers={len(theta)}",
            "--lasersTheta=" + ",".join(f"{t:.8f}" for t in theta),
            "--lasersZ=" + ",".join(f"{v:.4f}" for v in lz),
            "--lasersNumPhiPerTurn=" + ",".join([str(PHI)] * len(theta)),
            f"--lidarHeadPosition={head},{head},{head}"]


def job(arg):
    path, seq, idx, posqs, modes, keep = arg
    z = np.load(CACHE / f"{seq}.npz")
    a, c = np.nan_to_num(z["a"][idx][:64]), np.nan_to_num(z["c"][idx][:64])
    if keep > 1:
        # HB-163 (2026-12-19): a sparser sensor - only every keep-th laser (the lattice's laser assignment, sorted by
        # elevation, as LatticeFrames(laser_keep)); the laser table keeps the same lasers
        from pcc.lattice.sensor import read_lattice
        xyz_m, laser = read_lattice(path)
        xyz = xyz_m[laser % keep == 0] * 1000.0 + lidar.SENSOR_OFFSET_MM
        a, c = a[::keep], c[::keep]
    else:
        xyz = lidar.read_points(path).astype(np.float64) * 1000.0 + lidar.SENSOR_OFFSET_MM
    o = np.argsort(np.arctan(a))
    theta = np.arctan(a)[o]
    rows = []
    with tempfile.TemporaryDirectory(dir=ROOT / "outputs" / "tmp") as td:
        for q in posqs:
            vox = np.unique(np.round(xyz / q).astype(np.int64), axis=0)
            ply = os.path.join(td, f"vox{q}.ply")
            with open(ply, "w") as f:
                f.write(f"ply\nformat ascii 1.0\nelement vertex {len(vox)}\n"
                        "property float x\nproperty float y\nproperty float z\nend_header\n")
                np.savetxt(f, vox, fmt="%d")
            head = 131072.0 / q
            ang = angular_args(theta, c[o] * 1000.0 / q, head)
            for mode in modes:
                if mode == "pred":
                    args = ["--geomTreeType=1", *ang,
                            "--positionAzimuthScaleLog2=12", f"--positionAzimuthSpeed={round(2 ** 24 / PHI)}",
                            "--mergeDuplicatedPoints=1", "--sortInputByAzimuth=1", "--predGeomSort=2",
                            "--disableAttributeCoding=1"]
                elif mode.startswith("oct"):
                    # oct / octang: gpcc.cfg as ELiC (inferredDirectCodingMode 3); a trailing digit overrides IDCM
                    args = [f"--config={CFG}", "--disableAttributeCoding=1"]
                    if mode.startswith("octang"):
                        args += ang
                    if mode[-1].isdigit():
                        args.append(f"--inferredDirectCodingMode={mode[-1]}")
                else:
                    raise ValueError(mode)
                out = os.path.join(td, f"q{q}_{mode}.bin")
                rec = os.path.join(td, f"q{q}_{mode}_rec.ply")
                r = subprocess.run([str(TMC3), "--mode=0", *args, f"--uncompressedDataPath={ply}",
                                    f"--compressedStreamPath={out}"], capture_output=True, text=True)
                if r.returncode != 0:
                    rows.append(dict(file=path, seq=seq, posq=q, mode=mode, error=r.stderr[-400:]))
                    continue
                d = subprocess.run([str(TMC3), "--mode=1", f"--compressedStreamPath={out}",
                                    f"--reconstructedDataPath={rec}", "--outputBinaryPly=0"],
                                   capture_output=True, text=True)
                lossless = None
                if d.returncode == 0 and os.path.exists(rec):
                    g = np.unique(np.round(read_ply_xyz(rec)).astype(np.int64), axis=0)
                    lossless = bool(g.shape == vox.shape and (g == vox).all())
                    os.remove(rec)
                rows.append(dict(file=path, seq=seq, posq=q, mode=mode, n_points=len(xyz), n_vox=len(vox),
                                 bytes=os.path.getsize(out), bpp=os.path.getsize(out) * 8 / len(xyz),
                                 lossless=lossless))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--seqs", nargs="+", default=["08"], help="sequence ids or an alias (test, dev_val)")
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--frames", type=int, default=0, help="per sequence; 0 = all at the stride")
    ap.add_argument("--posq", type=int, nargs="+", default=[4, 16, 64])
    ap.add_argument("--modes", nargs="+", default=["pred"],
                    help="pred | oct | octang, octree modes with a trailing IDCM digit (oct0, oct1, octang0)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default="per_frame")
    ap.add_argument("--laser-keep", type=int, default=1, help="HB-163: keep every k-th laser (a sparser sensor)")
    ap.add_argument("--root", default="data/semantickitti",
                    help="dataset root with sequences/<seq>/velodyne (data/kitti360_seq: KITTI-360, ADR-0018)")
    args = ap.parse_args()
    (ROOT / "outputs" / "tmp").mkdir(parents=True, exist_ok=True)
    seqs = resolve_seqs(args.seqs[0]) if len(args.seqs) == 1 else resolve_seqs(args.seqs)
    jobs = []
    for seq in seqs:
        files = sorted((ROOT / args.root / "sequences" / seq / "velodyne").glob("*.bin"))
        sel = list(range(0, len(files), args.stride))
        if args.frames:
            sel = sel[: args.frames]
        jobs += [(str(files[i]), seq, i, args.posq, args.modes, args.laser_keep) for i in sel]
    print(f"{len(jobs)} frames, modes {args.modes}, posQ {args.posq}", flush=True)
    out = ROOT / "outputs" / "runs" / args.exp_id
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(args.workers) as pool:
        for i, rs in enumerate(pool.imap(job, jobs)):
            rows += rs
            if (i + 1) % 20 == 0:
                print(f"  {i + 1} / {len(jobs)} frames", flush=True)
                (out / f"{args.tag}.json").write_text(json.dumps(rows, indent=1))
    (out / f"{args.tag}.json").write_text(json.dumps(rows, indent=1))
    for mode in args.modes:
        for q in args.posq:
            rr = [r for r in rows if r["posq"] == q and r["mode"] == mode and "bpp" in r]
            if not rr:
                continue
            print(f"{mode} posQ {q}: frames {len(rr)}, bpp {np.mean([r['bpp'] for r in rr]):.4f}, "
                  f"lossless {sum(bool(r['lossless']) for r in rr)}/{len(rr)}, errors "
                  f"{sum(1 for r in rows if r['posq'] == q and r['mode'] == mode and 'error' in r)}", flush=True)


if __name__ == "__main__":
    main()
