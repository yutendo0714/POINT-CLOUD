"""Estimated-rate evaluation (cross-entropy bpp, per level) of an official ELiC checkpoint or one of our runs.

  # official weights on the SemanticKITTI test split (every 10th scan), all rates
  python scripts/eval/eval_rate.py --exp-id EXP-0009 --official SemanticKITTI --seqs test --stride 10
  # one of our runs (reads outputs/runs/<run>/config.yaml + model_final.pt; runs with data.sensor get the scan's
  # sensor model from outputs/cache/kitti_sensor, as in training)
  python scripts/eval/eval_rate.py --exp-id EXP-0002-test --run EXP-0002 --seqs test --stride 10

Rates are identical-distortion for all lossless-at-posQ codecs, so variants are compared by bpp at
each posQ (BD-rate between them reduces to the bpp ratios).
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.engine.evaluate import estimate_rate, summarize  # noqa: E402
from pcc.engine.train import resolve_seqs  # noqa: E402
from pcc.models.elic import ELiC, load_official_checkpoint  # noqa: E402
from pcc.models.factory import build_model  # noqa: E402
from pcc.utils.tracking import init_wandb  # noqa: E402


def load_model(args):
    if args.official:
        model = ELiC(32, 3, 5)
        load_official_checkpoint(model, str(ROOT / "third_party/ELiCv1/model" / args.official / "ELiCv1_K5.pt"))
        return model.cuda().eval(), {"official": args.official}
    run_dir = ROOT / "outputs" / "runs" / args.run
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = build_model(cfg["model"])
    model.load_state_dict(torch.load(run_dir / args.weights, map_location="cpu"))
    return model.cuda().eval(), {"run": args.run, "model": cfg["model"], "sensor": cfg.get("data", {}).get("sensor"),
                                 "prev_scan": bool(cfg.get("data", {}).get("prev_scan", False))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--official", choices=["SemanticKITTI", "Ford"])
    src.add_argument("--run")
    ap.add_argument("--weights", default="model_final.pt")
    ap.add_argument("--root", default=str(ROOT / "data" / "semantickitti"))
    ap.add_argument("--seqs", default="test")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--posq", type=float, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--dataset", choices=["kitti", "nuscenes"], default="kitti",
                    help="nuscenes (ADR-0016): --seqs is the split (val / test), keyframes, scene points")
    args = ap.parse_args()

    if args.dataset == "nuscenes":
        from pcc.data import nuscenes
        files = nuscenes.split_files(ROOT / ("data/nuscenes_test" if args.seqs == "test" else "data/nuscenes"),
                                     args.seqs, True, args.stride)
    else:
        files = lidar.semantickitti_files(args.root, resolve_seqs(args.seqs), args.stride)
    if args.max_frames:
        files = files[: args.max_frames]
    model, info = load_model(args)
    out_dir = ROOT / "outputs" / "runs" / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    run = init_wandb(args.exp_id, job_type="eval", group="eval-rate",
                     config=dict(info, seqs=args.seqs, stride=args.stride, n_frames=len(files), posq=args.posq),
                     enabled=not args.no_wandb)
    t = time.time()
    sensor_fn = None
    if info.get("sensor"):              # the cone / ray prior's side information (as in training, pcc.engine.train)
        from pcc.lattice.data import sensor_for

        with_fire = str(info["sensor"]) == "fire"
        with_prev = info.get("prev_scan", False)
        sensor_fn = lambda path: sensor_for(path, 0.0, with_fire, with_prev)  # noqa: E731
    df = estimate_rate(model, files, args.posq, sensor_fn=sensor_fn)
    df.to_csv(out_dir / "per_frame.csv", index=False)
    sm = summarize(df)
    sm.to_csv(out_dir / "summary.csv", index=False)
    print(f"{len(files)} frames in {time.time() - t:.0f}s")
    print(sm[["posq", "frames", "bpp"]].to_string(index=False))
    if run is not None:
        import wandb
        for _, r in sm.iterrows():
            run.summary[f"bpp_posQ{int(r['posq'])}"] = r["bpp"]
        run.log({"summary": wandb.Table(dataframe=sm)})
        run.finish()


if __name__ == "__main__":
    main()
