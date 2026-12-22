"""Where the hybrid's octree part spends its bits (2026-12-22, after HB-215's first pass): per octree level, and at the
finest levels ground vs the rest. The octree part (the lasers >= L, AnyPcc + cone; 0261 = fine-tuned on the hybrid's
part, 0202 = on whole scans) holds 53% of F2's real bytes at posQ 64 and 27% at 32. GPU (TorchSparse); dev 08 frames.

Per frame and posQ: the scan's octree-part voxels coded by the model with the per-node collection (UCMCone._collect),
recorded with each level's scale; per level the nodes, their bits and the share; for the last two levels the bits of
nodes whose centre is within 0.15 m of the frame's ground plane (RANSAC on the part's points, file frame) vs the rest.

  python scripts/analysis/octree_part_levels.py --weights outputs/runs/EXP-0261/model_final.pt --split 24 32
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from ground_cone_firstpass import ransac_plane  # noqa: E402

OFF = 131072.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="outputs/runs/EXP-0261/model_final.pt")
    ap.add_argument("--cone-max-mm", type=float, default=512.0)
    ap.add_argument("--split", type=int, nargs="+", default=[24, 32])
    ap.add_argument("--posq", type=float, nargs="+", default=[32.0, 64.0])
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--out", default="outputs/runs/ANA-HB215/octree_part_levels.json")
    a = ap.parse_args()
    from finetune import sensor_any, voxels
    from pcc.anypcc.model import UCMCone
    from pcc.data import lidar
    from pcc.lattice.data import read_lattice
    from torchsparse import SparseTensor

    model = UCMCone(64, 5, device="cuda", cone=True, max_node_mm=a.cone_max_mm)
    model.load_state_dict(torch.load(ROOT / a.weights, map_location="cpu"))
    model.eval()

    class Rec(list):                                   # each level's nodes with the level's scale
        def append(self, x):
            super().append((int(model._scale), x[0].detach().double().cpu().numpy(), x[1].detach().double().cpu().numpy()))

    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)]
    rng = np.random.default_rng(0)
    acc = {}
    with torch.no_grad():
        for f in files:
            xyz, laser = read_lattice(f)
            sensor = sensor_any(f, 0.0)
            for L in a.split:
                sel = laser >= L
                part = xyz[sel]
                rho = np.hypot(part[:, 0], part[:, 1])
                g = ransac_plane(part[(rho > 3) & (rho < 30)], rng)
                for q in a.posq:
                    C = voxels(part.astype(np.float64), q)
                    x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
                    model._collect = Rec()
                    tot = float(model(x, sensor=sensor, posq=q, return_bits=True))
                    rec = list(model._collect)
                    model._collect = None
                    key = f"L{L}_q{q:g}"
                    A = acc.setdefault(key, dict(points=0, voxels=0, bits=0.0, levels={}))
                    A["points"] += int(sel.sum())
                    A["voxels"] += int(len(C))
                    A["bits"] += tot
                    scales = sorted({s for s, _, _ in rec})
                    for s, cen, nb in rec:
                        lv = A["levels"].setdefault(str(s), dict(nodes=0, bits=0.0, ground_nodes=0, ground_bits=0.0))
                        lv["nodes"] += len(nb)
                        lv["bits"] += float(nb.sum())
                        if s in scales[:2]:                      # the two finest levels: ground vs the rest
                            pm = (cen * q - OFF) / 1000.0         # node centres (m, file frame)
                            dz = pm[:, 2] - (g[0] + g[1] * pm[:, 0] + g[2] * pm[:, 1])
                            gr = np.abs(dz) < 0.15
                            lv["ground_nodes"] += int(gr.sum())
                            lv["ground_bits"] += float(nb[gr].sum())
            print(Path(f).stem, flush=True)
    for key, A in acc.items():
        print(f"\n{key}: {A['points']} points, {A['voxels']} voxels, {A['bits'] / A['points']:.3f} bits / point, "
              f"{A['bits'] / A['voxels']:.3f} bits / voxel")
        for s in sorted(A["levels"], key=int):
            lv = A["levels"][s]
            gtxt = ""
            if lv["ground_nodes"]:
                gtxt = (f"; ground {lv['ground_nodes'] / lv['nodes']:.0%} of the nodes, "
                        f"{lv['ground_bits'] / max(lv['bits'], 1e-9):.0%} of the bits "
                        f"({lv['ground_bits'] / lv['ground_nodes']:.2f} vs "
                        f"{(lv['bits'] - lv['ground_bits']) / max(lv['nodes'] - lv['ground_nodes'], 1):.2f} bits / node)")
            print(f"  scale {int(s):5d}: {lv['nodes']:8d} nodes, {lv['bits'] / A['bits']:6.1%} of the bits, "
                  f"{lv['bits'] / lv['nodes']:.2f} bits / node{gtxt}")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(dict(weights=a.weights, rates=acc), indent=1))


if __name__ == "__main__":
    main()
