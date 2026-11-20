"""Bag-of-Encoders k-means centres on the CPU - for when the GPU is fully used by trainings. Equal to
scripts/compute_boe_centers.py on the GPU up to float rounding (dev train: max difference 2.5e-7; the level
histograms are integer counts, the k-means is seeded but its floating-point sums depend on the thread layout).

  CUDA_VISIBLE_DEVICES= python scripts/compute_boe_centers_cpu.py --dataset nuscenes --split train --stride 10 \
      --out outputs/runs/BOE-nusc/Centers_5.npy
torchsparse is replaced by an inert stub only because importing it initialises CUDA; no torchsparse op runs here.
"""
import sys, types
class _Any:
    def __init__(self, *a, **k): pass
    def __getattr__(self, n): return _Any
def _mod(name):
    m = types.ModuleType(name)
    def ga(n):
        if n.startswith("__"): raise AttributeError(n)
        return _Any
    m.__getattr__ = ga; m.__path__ = []; m.__file__ = f"<stub {name}>"; return m
for n in ("torchsparse", "torchsparse.nn", "torchsparse.nn.functional", "torchsparse.utils", "torchsparse.utils.collate", "torchsparse.backends"):
    sys.modules[n] = _mod(n)
import argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, torch
from pcc.data import lidar, nuscenes
from pcc.engine.train import compute_boe_centers, resolve_seqs

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["semantickitti", "nuscenes"], default="nuscenes")
ap.add_argument("--root", default=None)
ap.add_argument("--seqs", default="dev_train")
ap.add_argument("--split", default="train")
ap.add_argument("--stride", type=int, default=10)
ap.add_argument("--K", type=int, default=5)
ap.add_argument("--posq", type=float, default=4)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--grouping", default="nibble", help="octant grouping of the coder (nibble | parity, HB-48)")
ap.add_argument("--out", required=True)
args = ap.parse_args()
torch.set_num_threads(args.threads)
if args.dataset == "nuscenes":
    files = nuscenes.split_files(args.root or "data/nuscenes", args.split, True, args.stride)
else:
    files = lidar.semantickitti_files(args.root or ROOT / "data" / "semantickitti", resolve_seqs(args.seqs), args.stride)
print(len(files), f"frames ({args.dataset}, stride {args.stride})", flush=True)
centers = compute_boe_centers(files, args.K, "cpu", posq=args.posq, grouping=args.grouping)
out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
np.save(out, centers); print(np.round(centers, 3)); print("saved", out)
