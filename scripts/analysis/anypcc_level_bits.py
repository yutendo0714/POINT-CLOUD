"""Bits per octree level of AnyPcc + cone (HB-148's first number, 2026-12-10): how much of the coarse-rate cost sits in
the finest level(s)? If the levels above twice the voxel are cheap, a lattice refinement conditioned on that coarse
occupancy has a budget of (total - coarse) per point.

  python scripts/analysis/anypcc_level_bits.py --weights outputs/runs/EXP-0185/model_final.pt --posq 64 32 --n 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torchsparse import SparseTensor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
from finetune import voxels  # noqa: E402
from pcc.anypcc.model import UCMCone  # noqa: E402
from pcc.data import lidar  # noqa: E402
from pcc.engine.train import resolve_seqs  # noqa: E402
from pcc.lattice.data import sensor_for  # noqa: E402
from pcc.models.context.cone import cone_features  # noqa: E402


@torch.no_grad()
def level_bits(model: UCMCone, x: SparseTensor, sensor, posq: float) -> list[tuple[int, float, int]]:
    """[(node edge in voxels, bits of the level's child codes, nodes)] from the finest level up (as UCMCone.forward)."""
    from kit.op import z_order_sort
    data_ls = []
    while True:
        x = model.fog(x)
        data_ls.append((x.coords.clone(), x.feats.clone()))
        if x.coords.shape[0] < 64:
            break
    data_ls = data_ls[::-1]
    L = len(data_ls)
    out = []
    for depth in range(L - 1):
        x_C, x_O = data_ls[depth]
        gt_C, gt_O = data_ls[depth + 1]
        gt_C, gt_O = z_order_sort(gt_C, gt_O)
        x_F = model.prior_embedding(x_O.int()).view(-1, model.channels)
        xs = model.prior_resnet(SparseTensor(coords=x_C, feats=x_F))
        up_C, up_F = model.fcg(x_C, x_O, xs.feats)
        up_C, up_F = z_order_sort(up_C, up_F)
        up_F = model.target_embedding(up_F, up_C)
        feats = model.target_resnet(SparseTensor(coords=up_C, feats=up_F)).feats
        scale = 1 << (L - depth - 1)
        if model.cone and sensor is not None and scale * posq <= model.max_node_mm:
            feats = feats + model.cone_mlp(cone_features(gt_C[:, 1:], scale, float(posq), sensor, model.n_cones).to(feats.dtype))
        g1, g2 = model.get_3d_checkerboard_groups(gt_C)
        b = torch.zeros((), device=feats.device)
        if g1.sum() > 0:
            b = b + model._group(gt_C[g1], feats[g1], gt_O[g1], model.group1_spatial_conv_s0, model.group1_pred_head_s0,
                                 model.group1_pred_head_s1_emb, model.group1_spatial_conv_s1, model.group1_pred_head_s1)
        if g2.sum() > 0 and g1.sum() > 0:
            enh = model.aggregate_neighbor_features_efficient(gt_C, feats, g1, g2, gt_O)
            b = b + model._group(gt_C[g2], enh, gt_O[g2], model.group2_spatial_conv_s0, model.group2_pred_head_s0,
                                 model.group2_pred_head_s1_emb, model.group2_spatial_conv_s1, model.group2_pred_head_s1)
        elif g2.sum() > 0:
            b = b + model._group(gt_C[g2], feats[g2], gt_O[g2], model.group2_spatial_conv_s0, model.group2_pred_head_s0,
                                 model.group2_pred_head_s1_emb, model.group2_spatial_conv_s1, model.group2_pred_head_s1)
        out.append((scale, float(b), int(len(gt_C))))
    return out[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="outputs/runs/EXP-0185/model_final.pt")
    ap.add_argument("--posq", type=float, nargs="+", default=[64, 32])
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    model = UCMCone(64, 5, device="cuda", cone=True)
    model.load_state_dict(torch.load(ROOT / args.weights, map_location="cpu"))
    model.eval()
    files = lidar.semantickitti_files(ROOT / "data/semantickitti", resolve_seqs("test"), 50)
    files = files[:: max(1, len(files) // args.n)][: args.n]
    for q in args.posq:
        acc, npts, nvox = {}, 0, 0
        for f in files:
            xyz = lidar.read_points(f).astype(np.float64)
            C = voxels(xyz, q)
            x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
            for scale, bits, n in level_bits(model, x, sensor_for(f, 0.0), q):
                a = acc.setdefault(scale, [0.0, 0])
                a[0] += bits
                a[1] += n
            npts += len(xyz)
            nvox += len(C)
        tot = sum(v[0] for v in acc.values())
        print(f"posQ {q:g}: {len(files)} frames, {tot / npts:.4f} bpp (per input point), voxels / point {nvox / npts:.3f}")
        cum = 0.0
        for scale in sorted(acc):
            bits, n = acc[scale]
            cum += bits
            print(f"  nodes of {scale * q:6.0f} mm (children {scale * q / 2:5.0f} mm): {bits / npts:.4f} bpp "
                  f"({100 * bits / tot:4.1f}%), finest-up cumulative {cum / npts:.4f} bpp, {n / len(files):.0f} nodes / frame")


if __name__ == "__main__":
    main()
