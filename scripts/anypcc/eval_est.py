"""Estimated rate of AnyPcc variants on the test frames (EXP-0183 / 0184 and the official weights, 2026-12-10): bits /
input point from the model's probabilities (as our other estimates; EXP-0170b measured the official weights' real
bitstreams: 10.332 / 7.918 / 5.788 / 3.826 / 2.215 on the same 413 frames). Our offset grid, duplicates merged.

  python scripts/anypcc/eval_est.py --exp-id EXP-0183e --weights outputs/runs/EXP-0183/model_final.pt
  python scripts/anypcc/eval_est.py --exp-id EXP-0184e --weights outputs/runs/EXP-0184/model_final.pt --cone
  python scripts/anypcc/eval_est.py --exp-id EXP-0170e                      # the official weights
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
from finetune import CKPT, dataset_files, est_bits  # noqa: E402
from pcc.anypcc.model import UCMCone  # noqa: E402
from pcc.data import lidar  # noqa: E402
from pcc.data.lidar import resolve_seqs  # noqa: E402
from pcc.utils.tracking import init_wandb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--weights", default=None, help="state dict of a fine-tuned run (default: the official weights)")
    ap.add_argument("--cone", action="store_true")
    ap.add_argument("--prev", choices=["raw", "render", "both"], default=None,
                    help="previous-scan prior (inter; ICP poses on 11-21; the first scan of a sequence has none)")
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--cone-max-mm", type=float, default=128.0)
    ap.add_argument("--child-split", choices=["z", "sensor"], default="z", help="HB-142: the 4-child stages")
    ap.add_argument("--dataset", choices=["kitti", "nuscenes", "kitti360"], default="kitti")
    ap.add_argument("--split", default="test", help="kitti: test (11-21); nuscenes (ADR-0016): val for decisions, test once")
    ap.add_argument("--posq", type=float, nargs="+", default=[4, 8, 16, 32, 64])
    args = ap.parse_args()
    model = UCMCone(64, 5, device="cuda", cone=args.cone, prev=args.prev, max_node_mm=args.cone_max_mm, split=args.child_split)
    if args.weights:
        model.load_state_dict(torch.load(ROOT / args.weights, map_location="cpu"))
    else:
        model.load_upstream(str(CKPT))
    model.eval()
    files = dataset_files(args.dataset, args.split, args.stride)
    out = ROOT / "outputs/runs" / args.exp_id
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for q in args.posq:
            for f in files:
                bits, n = est_bits(model, f, q)
                rows.append(dict(file=f, posq=q, n_points=n, bits=bits, bpp=bits / n))
            print(f"posQ {q:g}: {len(files)} frames, bpp {np.mean([r['bpp'] for r in rows if r['posq'] == q]):.4f}", flush=True)
    (out / "per_frame.json").write_text(json.dumps(rows, indent=1))
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    run = init_wandb(args.exp_id, job_type="eval", group="eval-rate",
                     config=dict(codec="AnyPcc (ported UCM, estimated)", weights=args.weights or "official", cone=args.cone,
                                 dataset=args.dataset, split=args.split,
                                 prev=args.prev,
                                 stride=args.stride, posq=args.posq, n_frames=len(files)))
    if run is not None:
        for q in args.posq:
            run.summary[f"bpp_posQ{int(q)}"] = float(np.mean([r["bpp"] for r in rows if r["posq"] == q]))
        run.finish()


if __name__ == "__main__":
    main()
