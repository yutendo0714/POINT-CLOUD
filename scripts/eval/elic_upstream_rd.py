"""RD evaluation with the *unmodified* upstream ELiC codec (third_party/ELiCv1).

For every posQ: compress.py -> decompress.py -> eval.py (pc_error D1/D2), then aggregate
bpp / PSNR / timing, check lossless reconstruction, write a summary CSV and log to wandb.

Usage (from the repo root, after `source env/activate.sh`):
  python scripts/eval/elic_upstream_rd.py --exp-id EXP-0001 --dataset KITTI \
      --input-glob 'third_party/ELiCv1/data/SemanticKITTIExample/*.ply'
  python scripts/eval/elic_upstream_rd.py --exp-id EXP-0001 --dataset Ford \
      --input-glob 'third_party/ELiCv1/data/FordExample/*.ply'

Notes on the upstream scripts:
  * They pass results between each other through "<tag>_K<K>_posQ<q>.csv" in the working directory,
    where <tag> is "KITTI"/"Ford" depending on the input glob string. We run each posQ in its own
    directory whose path contains the tag, and normalise the CSV name after compression.
  * eval.py feeds the *input* file to pc_error, so inputs must be .ply (not KITTI .bin).
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "third_party" / "ELiCv1"
sys.path.insert(0, str(ROOT / "src"))

from pcc.utils.tracking import init_wandb  # noqa: E402

DATASETS = {
    # ckpt, pre-quantised input?, pc_error peak value (same as upstream eval.py)
    "KITTI": dict(ckpt=UP / "model/SemanticKITTI/ELiCv1_K5.pt", prequant=False, resolution=59.70),
    "Ford": dict(ckpt=UP / "model/Ford/ELiCv1_K5.pt", prequant=True, resolution=30000.0),
    # KITTI frames already quantised to 1 mm (SparsePCGC test data): KITTI weights, Ford-style input handling
    "KITTI_q1mm": dict(ckpt=UP / "model/SemanticKITTI/ELiCv1_K5.pt", prequant=True, resolution=30000.0),
}


def upstream_tool(name: str) -> Path:
    """Upstream ships pc_error_d / tmc3 without the executable bit: use an executable copy in outputs/tools."""
    import shutil
    import stat

    dst = ROOT / "outputs" / "tools" / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(UP / "third_party" / name, dst)
        dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return dst


def run(cmd: list, cwd: Path, log: Path) -> None:
    env = dict(os.environ, PYTHONPATH=str(UP))
    with open(log, "a") as f:
        f.write(f"\n$ (cd {cwd}) {' '.join(map(str, cmd))}\n")
        f.flush()
        subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def read_xyz(path: str) -> np.ndarray:
    """Read xyz from an ASCII ply / KITTI bin (same parser semantics as upstream src/io.py)."""
    if path.endswith(".bin"):
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    rows = []
    with open(path) as f:
        for line in f:
            try:
                vals = [float(v) for v in line.split()]
            except ValueError:
                continue
            if len(vals) >= 3:
                rows.append(vals[:3])
    return np.asarray(rows, dtype=np.float64)


def quantised_unique(xyz: np.ndarray, posq: int, prequant: bool) -> np.ndarray:
    """Upstream quantisation: (m -> mm unless pre-quantised) + 131072, / posQ, round; then unique."""
    q = xyz if prequant else xyz / 0.001
    if prequant and q.min() < 0:
        q = q + 131072
    elif not prequant:
        q = q + 131072
    q = np.round(q / posq).astype(np.int64)
    return np.unique(q, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--input-glob", required=True)
    ap.add_argument("--posq", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--ckpt", default=None, help="override checkpoint (default: official one)")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    ckpt = Path(args.ckpt).resolve() if args.ckpt else cfg["ckpt"]
    input_glob = args.input_glob if os.path.isabs(args.input_glob) else str(ROOT / args.input_glob)
    inputs = sorted(glob.glob(input_glob))
    if not inputs:
        raise SystemExit(f"no inputs match {input_glob}")
    out_root = ROOT / "outputs" / "runs" / args.exp_id / args.dataset   # path contains the tag
    out_root.mkdir(parents=True, exist_ok=True)
    log = out_root / "upstream.log"

    run_wb = init_wandb(f"{args.exp_id}-{args.dataset}", job_type="eval", group=args.exp_id,
                        tags=["elic-upstream", args.dataset],
                        config=dict(dataset=args.dataset, input_glob=args.input_glob, n_frames=len(inputs),
                                    posq=args.posq, channels=args.channels, ckpt=str(ckpt.relative_to(ROOT))),
                        enabled=not args.no_wandb)

    summary = []
    for q in args.posq:
        wd = out_root / f"posQ{q}"
        # upstream eval.py looks for the decoded .ply next to the .bin -> same folder for both
        bin_dir = ply_dir = wd / "codec"
        wd.mkdir(parents=True, exist_ok=True)
        pre = ["--is_data_pre_quantized=True"] if cfg["prequant"] else []  # upstream uses type=bool
        run([sys.executable, UP / "compress.py", f"--input_glob={input_glob}", f"--output_folder={bin_dir}",
             f"--posQ={q}", f"--channels={args.channels}", f"--ckpt={ckpt}", *pre], wd, log)
        produced = sorted(wd.glob(f"*_K*_posQ{q}.csv"))
        # upstream decompress.py re-opens the CSV under its own tag (from the path): keep that name
        tag = "Ford" if "Ford" in str(bin_dir) else "KITTI"
        csv = wd / f"{tag}_K5_posQ{q}.csv"
        if produced and produced[0] != csv:
            produced[0].rename(csv)
        run([sys.executable, UP / "decompress.py", f"--input_glob={bin_dir}/*.bin", f"--output_folder={ply_dir}",
             f"--channels={args.channels}", f"--ckpt={ckpt}", *pre], wd, log)
        run([sys.executable, UP / "eval.py", f"--csv_filename={csv}",
             f"--pcc_metric_path={upstream_tool('pc_error_d')}", f"--resolution={cfg['resolution']}"], wd, log)

        df = pd.read_csv(csv)
        # Lossless check: decoded point set == quantised input point set (at this posQ)
        exact = []
        for in_f, out_f in zip(df["in_file"], df["out_file"]):
            ref = quantised_unique(read_xyz(in_f), q, cfg["prequant"])
            dec = read_xyz(out_f.replace(".bin", ".ply"))
            dec = quantised_unique(dec, q, cfg["prequant"])
            exact.append(ref.shape == dec.shape and bool(np.all(ref == dec)))
        df["lossless_ok"] = exact
        df.to_csv(csv, index=False)
        row = dict(posQ=q, n=len(df), bpp=df["bpp"].mean(), d1_psnr=df["D1 PSNR"].mean(),
                   d2_psnr=df["D2 PSNR"].mean(), enc_time=df["enc_time"].mean(),
                   dec_time=df["dec_time"].mean(), lossless_ok=all(exact))
        summary.append(row)
        print(f"[{args.dataset}] posQ={q:3d}  bpp={row['bpp']:.4f}  D1={row['d1_psnr']:.3f}  "
              f"enc={row['enc_time']:.3f}s dec={row['dec_time']:.3f}s  lossless={row['lossless_ok']}", flush=True)
        if run_wb is not None:
            run_wb.log({f"posQ{q}/{k}": v for k, v in row.items() if k != "posQ"})

    out = pd.DataFrame(summary)
    out.to_csv(out_root / "summary.csv", index=False)
    print(out.to_string(index=False))
    if run_wb is not None:
        import wandb
        run_wb.log({"rd_table": wandb.Table(dataframe=out)})
        run_wb.summary["all_lossless"] = bool(out["lossless_ok"].all())
        run_wb.finish()
    return 0 if out["lossless_ok"].all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
