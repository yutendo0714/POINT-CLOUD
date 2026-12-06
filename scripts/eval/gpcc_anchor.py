"""G-PCC (tmc3) anchor rates on SemanticKITTI, on the same quantisation grid as ELiC.

Input scans (m) -> mm + 131072 offset -> tmc3 with positionQuantizationScale = 1/posQ (octree geometry,
duplicate merging, i.e. lossless at the quantised grid like ELiC). Hence D1 PSNR is identical to ELiC's at
each posQ and BD-rate reduces to bpp ratios. bpp = bitstream bits / number of input points (as upstream).

  python scripts/eval/gpcc_anchor.py --exp-id EXP-0010 --seqs test --stride 50 --workers 2
Config: third_party/ELiCv1/third_party/gpcc.cfg (as used by ELiC: angular coding disabled).
"""
import argparse
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.engine.train import resolve_seqs  # noqa: E402
from pcc.utils.tracking import init_wandb  # noqa: E402

TMC3 = ROOT / "outputs" / "tools" / "tmc3"
CFG = ROOT / "third_party" / "ELiCv1" / "third_party" / "gpcc.cfg"


def ensure_tmc3() -> None:
    if not TMC3.exists():
        import shutil
        TMC3.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "third_party/ELiCv1/third_party/tmc3", TMC3)
        TMC3.chmod(0o755)


def ply_vertex_count(path: str) -> int:
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"element vertex"):
                return int(line.split()[-1])
            if line.startswith(b"end_header"):
                break
    raise ValueError(f"no vertex count in {path}")


def encode(job):
    path, posqs, cfg, extra = job
    rows = []
    with tempfile.TemporaryDirectory(dir=ROOT / "outputs" / "tmp") as td:
        if path.endswith(".ply"):   # already in mm (e.g. MPEG Ford 1 mm frames): passed to tmc3 as is
            ply, n_points = path, ply_vertex_count(path)
        else:                       # SemanticKITTI .bin (m) -> mm + 131072, as ELiC
            xyz = lidar.read_points(path).astype(np.float64) * 1000.0 + lidar.SENSOR_OFFSET_MM
            ply, n_points = os.path.join(td, "in.ply"), len(xyz)
            with open(ply, "w") as f:
                f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\n"
                        "property float x\nproperty float y\nproperty float z\nend_header\n")
                np.savetxt(f, xyz, fmt="%.3f")
        for q in posqs:
            out = os.path.join(td, f"q{q}.bin")
            subprocess.run([str(TMC3), "--mode=0", f"--config={cfg}", *extra, f"--uncompressedDataPath={ply}",
                            f"--compressedStreamPath={out}", f"--positionQuantizationScale={1.0 / q}"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            rows.append(dict(file=path, posq=q, n_points=n_points, bytes=os.path.getsize(out),
                             bpp=os.path.getsize(out) * 8 / n_points))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--root", default=str(ROOT / "data" / "semantickitti"))
    ap.add_argument("--seqs", default="test")
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--posq", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--tmc3-arg", action="append", default=[],
                    help="extra tmc3 option after the config (overrides it), e.g. --tmc3-arg=--mergeDuplicatedPoints=0")
    ap.add_argument("--input-glob", help="1 mm .ply frames passed to tmc3 directly (instead of SemanticKITTI)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-frame", type=int, default=None,
                    help="keep frames with index <= this (450 with stride 50: SparsePCGC's 110 KITTI test frames)")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()
    ensure_tmc3()
    (ROOT / "outputs" / "tmp").mkdir(parents=True, exist_ok=True)
    if args.input_glob:
        import glob
        files = sorted(glob.glob(args.input_glob if os.path.isabs(args.input_glob) else str(ROOT / args.input_glob)))
    else:
        files = lidar.semantickitti_files(args.root, resolve_seqs(args.seqs), args.stride)
    if args.max_frame is not None:
        files = [f for f in files if int(Path(f).stem) <= args.max_frame]
    out_dir = ROOT / "outputs" / "runs" / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    run = init_wandb(args.exp_id, job_type="eval", group="gpcc-anchor",
                     config=dict(seqs=args.seqs, stride=args.stride, n_frames=len(files), posq=args.posq,
                                 gpcc_cfg=Path(args.config).name, max_frame=args.max_frame,
                                 tmc3_args=args.tmc3_arg, input_glob=args.input_glob), enabled=not args.no_wandb)
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.imap(encode, [(f, args.posq, args.config, args.tmc3_arg) for f in files]) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_frame.csv", index=False)
    sm = df.groupby("posq").agg(frames=("bpp", "size"), bpp=("bpp", "mean")).reset_index()
    sm.to_csv(out_dir / "summary.csv", index=False)
    print(sm.to_string(index=False))
    if run is not None:
        import wandb
        for _, r in sm.iterrows():
            run.summary[f"bpp_posQ{int(r['posq'])}"] = r["bpp"]
        run.log({"summary": wandb.Table(dataframe=sm)})
        run.finish()


if __name__ == "__main__":
    main()
