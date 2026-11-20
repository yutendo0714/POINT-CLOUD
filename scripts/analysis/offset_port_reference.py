"""Reference outputs of the official SparsePCGC offset network (MinkowskiEngine) for the TorchSparse port check.

  .venv-me/bin/python scripts/analysis/offset_port_reference.py --ply <decoded ELiC ply> --posq 16 --out ref.npz
Writes the grid coordinates q (N, 3) and the ME offsets aligned with them; tests/test_offset_port.py compares
the port against it. Runs on the CPU (map_location) so it never competes for the GPU.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs" / "work" / "SparsePCGC"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--posq", type=int, default=16)
    ap.add_argument("--origin", type=float, default=131072.0)
    ap.add_argument("--radius-mm", type=float, default=20000.0, help="crop around the sensor (keeps it quick)")
    ap.add_argument("--ckpt", default="/dpl/sparsepcgc/ckpts/sparse_offset/epoch_last.pth")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import MinkowskiEngine as ME
    import open3d as o3d
    from models.model_offset import OffsetModel

    pts = np.asarray(o3d.io.read_point_cloud(args.ply).points)
    pts = pts[np.abs(pts[:, :2]).max(1) < args.radius_mm]
    q = np.unique(np.round((pts + args.origin) / args.posq).astype(np.int32), axis=0)
    model = OffsetModel(kernel_size=5)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu")["model"])
    model.eval()
    coords, feats = ME.utils.sparse_collate([torch.from_numpy(q)], [torch.ones((len(q), 1))])
    x = ME.SparseTensor(features=feats, coordinates=coords, tensor_stride=1, device="cpu")
    with torch.no_grad():
        out = model.offset_decoder(x)
    C, F = out.C[:, 1:].numpy(), out.F.numpy()
    order = {tuple(c): i for i, c in enumerate(C)}
    off = F[[order[tuple(c)] for c in q]]
    np.savez(args.out, q=q, offset=off, posq=args.posq)
    print(f"[ref] {len(q)} voxels, offset mean {off.mean(0).round(4)}, std {off.std(0).round(4)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
