"""Which rings do the 12 selected neighbours come from? (B2: local-only nearest 12, C1g: nearest 12 of local+scan)

Same frames / levels / ring criterion as ANA-0002 ("same ring": |d_elev| < 0.2 deg, "adjacent": 0.2-1.0 deg;
KITTI has no ring ids). Result: docs/worklog/2026-12-02.md.

  python scripts/analysis/selected_ring_share.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.engine.evaluate import frame_bxyz  # noqa: E402
from pcc.graph.neighbors import build_candidates, spherical  # noqa: E402
from pcc.models.elic import ELiC, SENSOR_OFFSET_MM  # noqa: E402

K = 12
POSQ = 4.0
FILES = [str(ROOT / f"third_party/ELiCv1/data/SemanticKITTIExample/sample_000{i}.ply") for i in (1, 2)]


def select_nearest(coords, cand, valid, k):
    ci = cand.clamp_min(0)
    d2 = (coords[ci].float() - coords[:, None, :].float()).pow(2).sum(-1)
    score = torch.where(valid, -d2, torch.full_like(d2, -float("inf")))
    _, order = torch.sort(score, dim=1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(order.shape[1], device=order.device).expand_as(order))
    keep = valid & (rank < k)
    return torch.where(keep, cand, torch.full_like(cand, -1))


def ring_stats(sel, el, az):
    valid = sel >= 0
    ci = sel.clamp_min(0)
    d_el = (el[ci] - el[:, None]).abs() * 180 / math.pi
    d_az = (torch.remainder(az[ci] - az[:, None] + math.pi, 2 * math.pi) - math.pi).abs() * 180 / math.pi
    n = valid.sum().clamp_min(1)
    same = valid & (d_el < 0.2)
    adj = valid & (d_el >= 0.2) & (d_el <= 1.0)
    adj_cov = (adj & (d_az <= 0.5)).any(1).float().mean().item()  # ANA-0002 criterion, per node
    return dict(same=(same.sum() / n).item(), adj=(adj.sum() / n).item(),
                far=((valid & (d_el > 1.0)).sum() / n).item(), adj_cov=adj_cov)


rows = []
for f in FILES:
    bxyz = frame_bxyz(f, POSQ, prequantized=False, device="cuda")
    levels = ELiC.build_hierarchy(bxyz)
    B = 2 + len(levels)
    for i, (x_C, _) in enumerate(levels):
        b = 2 + i
        if b < 11:
            continue
        coords = x_C[:, 1:].contiguous()
        N = coords.shape[0]
        origin = torch.full((3,), SENSOR_OFFSET_MM / POSQ / 2 ** (B - b), device="cuda")
        _, az, el = spherical(coords, origin)
        c = build_candidates(coords, origin, k_local=16, morton_window=16, scan_window=8)
        cand, local = c["cand"], c["local"]
        valid = cand >= 0
        b2 = select_nearest(coords, cand, valid & local, K)          # B2: local candidates only
        c1g = select_nearest(coords, cand, valid, K)                 # C1g: dist_all
        exact = torch.from_numpy(cKDTree(coords.cpu().numpy()).query(coords.cpu().numpy(), k=K + 1)[1][:, 1:]).cuda()
        row = dict(file=Path(f).name, bitdepth=b, voxel_mm=POSQ * 2 ** (B - b), nodes=N)
        for name, sel in (("B2", b2), ("C1g", c1g), ("exact12", exact), ("pool32", torch.where(valid, cand, -1))):
            for key, v in ring_stats(sel, el, az).items():
                row[f"{name}_{key}"] = v
        # how many of C1g's selected neighbours are scan-only candidates (not in the local 16)
        sel_mask = c1g >= 0
        row["C1g_from_scan"] = ((sel_mask & ~local).sum() / sel_mask.sum()).item()
        # nodes whose selected set changes between B2 and C1g
        s_b2 = torch.sort(torch.where(b2 >= 0, b2, -1), dim=1).values
        s_c1 = torch.sort(torch.where(c1g >= 0, c1g, -1), dim=1).values
        row["nodes_changed"] = (s_b2 != s_c1).any(1).float().mean().item()
        # recall of the exact 12-NN
        for name, sel in (("B2", b2), ("C1g", c1g)):
            hit = (sel[:, :, None] == exact[:, None, :]).any(1).float().mean().item()
            row[f"{name}_recall12"] = hit
        rows.append(row)

df = pd.DataFrame(rows).drop(columns=["file"]).groupby("bitdepth").mean()
pd.set_option("display.width", 250)
cols1 = ["voxel_mm", "nodes", "B2_same", "B2_adj", "C1g_same", "C1g_adj", "exact12_same", "exact12_adj",
         "pool32_same", "pool32_adj"]
cols2 = ["B2_adj_cov", "C1g_adj_cov", "exact12_adj_cov", "pool32_adj_cov", "C1g_from_scan", "nodes_changed",
         "B2_recall12", "C1g_recall12"]
print(df[cols1].round(3).to_string())
print(df[cols2].round(3).to_string())
