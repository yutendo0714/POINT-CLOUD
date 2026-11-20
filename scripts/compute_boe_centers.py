"""Compute Bag-of-Encoders k-means centres once for a training split (shared by all runs of a protocol).

  python scripts/compute_boe_centers.py --seqs dev_train --stride 10 --K 5 --out outputs/runs/BOE-dev/Centers_5.npy
  python scripts/compute_boe_centers.py --dataset nuscenes --root data/nuscenes --split train --stride 10 \
      --out outputs/runs/BOE-nusc/Centers_5.npy
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.engine.train import compute_boe_centers, resolve_seqs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["semantickitti", "nuscenes"], default="semantickitti")
    ap.add_argument("--root", default=str(ROOT / "data" / "semantickitti"))
    ap.add_argument("--seqs", default="dev_train", help="semantickitti sequences (alias or list)")
    ap.add_argument("--split", default="train", help="nuscenes official split")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--posq", type=float, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.dataset == "nuscenes":
        from pcc.data import nuscenes
        files, what = nuscenes.split_files(args.root, args.split, True, args.stride), f"nuscenes {args.split}"
    else:
        files, what = lidar.semantickitti_files(args.root, resolve_seqs(args.seqs), args.stride), args.seqs
    print(f"{len(files)} frames from {what} (stride {args.stride})", flush=True)
    centers = compute_boe_centers(files, args.K, "cuda", posq=args.posq)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, centers)
    print(np.round(centers, 3))


if __name__ == "__main__":
    main()
