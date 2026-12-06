"""D1/D2 of post-decoding offset refinement at equal bits (HB-33 / HB-34).

All our codecs are lossless at a given posQ, so a frame's decoded cloud is its posQ grid, whatever the codec.
The bits do not depend on the refinement: the comparison is D1/D2 PSNR at each posQ (same frames, one pc_error,
one reference per frame). With --bpp-csv (posQ,bpp of a codec on the same frames) BD-rates are reported too.

  python scripts/eval/eval_offset.py --exp-id EXP-0060 --frames dev_val --posq 4 8 16 32 64 \
      --model grid --model official --model O-A=outputs/runs/EXP-0060/model_final.pt
Models: grid (q * posQ, no refinement) | official (SparsePCGC's weights, TorchSparse port) | NAME=<our ckpt>.
Frames: dev_val (SemanticKITTI 08, every 10th, first 200 = the dev protocol) | a glob of .bin / 1 mm .ply files.
Reference: the 1 mm input with Open3D kNN=16 normals (as SparsePCGC's test script); pc_error peak 30000 (1 mm).
"""
from __future__ import annotations

import argparse
import glob
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
from pcc.analysis.bdrate import bd_rate  # noqa: E402
from pcc.data import lidar  # noqa: E402
from rd_same_frames import pc_error  # noqa: E402

OFFICIAL = "/dpl/sparsepcgc/ckpts/sparse_offset/epoch_last.pth"


def write_ply(path: Path, xyz: np.ndarray, normals: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    props = "property float x\nproperty float y\nproperty float z\n"
    if normals is not None:
        props += "property float nx\nproperty float ny\nproperty float nz\n"
        xyz = np.concatenate([xyz, normals], axis=1)
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\n{props}end_header\n")
        np.savetxt(f, xyz, fmt="%.6g")


def load_frames(spec: str, max_frames: int) -> tuple[list[str], bool]:
    if spec == "dev_val":
        files = lidar.semantickitti_files(ROOT / "data" / "semantickitti", lidar.KITTI_DEV_VAL, 10)[:max_frames]
        return files, False
    files = sorted(glob.glob(spec))[:max_frames]
    return files, all(f.endswith(".ply") for f in files)   # 1 mm .ply (SparsePCGC test data) vs raw .bin (m)


def frame_1mm(path: str, prequantized: bool) -> np.ndarray:
    xyz = lidar.read_points(path).astype(np.float64)
    q = xyz if prequantized else np.round(xyz / 0.001)
    return np.unique(q.astype(np.int64), axis=0)          # 1 mm, sensor at 0


def build(spec: str, device: str):
    from pcc.models.factory import build_model
    from pcc.models.offset import OffsetNet, load_official_offset

    if spec == "grid":
        return "grid", None
    if spec == "official":
        m = OffsetNet().to(device).eval()
        load_official_offset(m, OFFICIAL)
        return "official", m
    name, path = spec.split("=", 1)
    st = torch.load(path, map_location=device)
    m = build_model(st["cfg"]["model"]).to(device).eval()
    m.load_state_dict(st["model"])
    return name, m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--frames", default="dev_val")
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--tag", default=None, help="output sub-folder (default: the frames spec)")
    ap.add_argument("--posq", type=float, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--bpp-csv", default=None, help="CSV with posQ,bpp of a codec on the same frames (BD-rates)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    from pcc.engine.train_offset import grid_level, offset_targets
    device = "cuda"
    files, prequant = load_frames(args.frames, args.max_frames)
    tag = args.tag or ("dev_val" if args.frames == "dev_val" else Path(args.frames).parent.name)
    out = ROOT / "outputs" / "runs" / args.exp_id / "eval_offset" / tag
    models = [build(s, device) for s in args.model]
    off = lidar.SENSOR_OFFSET_MM
    rows, jobs = [], []
    for f in files:
        frame = Path(f).parent.parent.name + "_" + Path(f).name.split(".")[0] if not prequant else Path(f).stem
        x = frame_1mm(f, prequant)
        ref = out / "ref" / f"{frame}.ply"
        if not ref.exists():
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(x.astype(np.float64))
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=16))
            write_ply(ref, x.astype(np.float64), np.asarray(pcd.normals))
        xt = torch.from_numpy(x + off).to(device)
        for q in args.posq:
            grid, _ = offset_targets(xt, q)
            for name, m in models:
                dec = out / name / f"posQ{int(q)}" / f"{frame}.ply"
                if not dec.exists():
                    if m is None:
                        pts = grid.double() * q
                    else:
                        with torch.no_grad():
                            pts = m.refine(grid, q, grid_level(grid, q)).double()
                    write_ply(dec, (pts - off).cpu().numpy())
                rows.append(dict(frame=frame, posQ=q, model=name, n_points=len(x)))
                jobs.append(dict(ref=str(ref), dec=str(dec), peak=30000.0))
        print(f"[eval_offset] {frame}: {len(x)} points", flush=True)
    with Pool(args.workers) as pool:
        res = pool.map(pc_error, jobs, chunksize=4)
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame(res)], axis=1)
    df.to_csv(out / "per_frame.csv", index=False)
    curve = df.groupby(["model", "posQ"]).agg(n=("frame", "size"), d1=("d1", "mean"), d2=("d2", "mean")).reset_index()
    base = curve[curve["model"] == "grid"].set_index("posQ")
    if len(base):
        curve["d1_gain"] = curve["d1"] - curve["posQ"].map(base["d1"])
        curve["d2_gain"] = curve["d2"] - curve["posQ"].map(base["d2"])
    if args.bpp_csv:
        bpp = pd.read_csv(args.bpp_csv).set_index("posQ")["bpp"]
        curve["bpp"] = curve["posQ"].map(bpp)
    curve.to_csv(out / "curves.csv", index=False)
    print(curve.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    summary = {}
    if args.bpp_csv and len(base):
        b = curve[curve["model"] == "grid"].dropna(subset=["bpp"])
        for name, c in curve.groupby("model"):
            c = c.dropna(subset=["bpp"])
            if name == "grid" or len(c) < 2:
                continue
            for k in ("d1", "d2"):
                summary[f"{name}/bd_rate_{k}_vs_grid_%"] = bd_rate(b["bpp"], b[k], c["bpp"], c[k])
        print("\n".join(f"{k}: {v:+.2f}" for k, v in summary.items()))
    if not args.no_wandb:
        import wandb
        from pcc.utils.tracking import init_wandb
        run = init_wandb(f"{args.exp_id}-eval_offset-{tag}", job_type="eval", group=args.exp_id,
                         tags=["eval-offset", tag], config=dict(frames=args.frames, n_frames=len(files),
                                                                posq=args.posq, models=args.model))
        if run is not None:
            run.log({"curves": wandb.Table(dataframe=curve)})
            run.summary.update(summary)
            run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
