"""Post-decoding offset refinement with SparsePCGC's offset network, applied to another codec's decoded clouds.

The offset network (SparsePCGC models/model_offset.py, official weights) sees only the decoded occupancy on the
quantised grid (all-ones features, exactly what SparsePCGC's decoder hands it) and predicts each point's
position inside its voxel; it is translation-equivariant (sparse convolutions), so it runs on ELiC's grid
(origin -131072 mm) unchanged. The bitstream is untouched: the rate stays the source codec's.

  .venv-me/bin/python scripts/eval/offset_refine.py --src outputs/runs/EXP-0054/KITTI_q1mm \
      --dst outputs/runs/EXP-0055/KITTI_q1mm
Writes <dst>/posQ<q>/codec/<frame>.ply and <dst>/posQ<q>/<csv name> (the source CSV with out_file pointing to
the refined cloud), i.e. a run folder that scripts/eval/rd_same_frames.py --elic can score.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "outputs" / "work" / "SparsePCGC"   # copy made by scripts/eval/sparsepcgc_upstream.sh


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="run folder of scripts/eval/elic_upstream_rd.py")
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--origin", type=float, default=131072.0, help="decoded = q * posQ - origin (ELiC, 1 mm data)")
    ap.add_argument("--ckpt", default="/dpl/sparsepcgc/ckpts/sparse_offset/epoch_last.pth")
    args = ap.parse_args()

    sys.path.insert(0, str(WORK))
    import MinkowskiEngine as ME
    import open3d as o3d
    from data_utils.inout import write_ply_o3d
    from models.model_offset import OffsetModel

    device = torch.device("cuda")
    model = OffsetModel(kernel_size=5).to(device)   # as in test_ours_sparse.py
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    model.eval()

    for csv in sorted(args.src.glob("posQ*/*_K*_posQ*.csv")):
        q = int(re.search(r"posQ(\d+)", csv.parent.name).group(1))
        df = pd.read_csv(csv)
        out_dir = args.dst / csv.parent.name / "codec"
        out_dir.mkdir(parents=True, exist_ok=True)
        new_out, t0 = [], time.time()
        for _, r in df.iterrows():
            dec = Path(r["out_file"]).with_suffix(".ply")
            dst = out_dir / dec.name
            if not dst.exists():
                pts = np.asarray(o3d.io.read_point_cloud(str(dec)).points, dtype=np.float64)
                g = (pts + args.origin) / q
                gi = np.round(g)
                if np.abs(g - gi).max() > 1e-3:
                    raise SystemExit(f"{dec}: not on the posQ={q} grid with origin {args.origin}")
                coords = torch.from_numpy(np.unique(gi.astype(np.int32), axis=0))
                coords, feats = ME.utils.sparse_collate([coords], [torch.ones((len(coords), 1)).float()])
                x = ME.SparseTensor(features=feats, coordinates=coords, tensor_stride=1, device=device)
                refined = model.upscale(x, posQuantscale=q) - args.origin   # (q + offset) * posQ - origin
                write_ply_o3d(str(dst), refined, dtype="float32")
            new_out.append(str(dst.with_suffix(".bin")))   # rd_same_frames reads the .ply next to out_file
        df["out_file"] = new_out
        df.to_csv(args.dst / csv.parent.name / csv.name, index=False)
        print(f"[offset_refine] posQ={q:3d}: {len(df)} frames in {time.time() - t0:.1f}s "
              f"(max GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
