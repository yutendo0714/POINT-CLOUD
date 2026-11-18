"""ANA-0002: quality and cost of the decoder-reproducible candidate neighbourhoods (pcc.graph.neighbors).

For each frame / hierarchy level it reports
  * recall of the exact Cartesian k-NN (scipy cKDTree) by Morton-window candidates (several W, +-shift)
  * cross-ring coverage: fraction of voxels whose candidates contain a voxel on an adjacent ring
    (|d_elev| in [lo, hi] deg and |d_az| <= az_tol deg), for local-only vs local+scan candidates
  * GPU time of build_candidates

Usage:
  python scripts/analysis/neighbor_recall.py third_party/ELiCv1/data/SemanticKITTIExample/*.ply --posq 4
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pcc.engine.evaluate import frame_bxyz  # noqa: E402
from pcc.graph.neighbors import (_window_from_order, build_candidates, dedup_rows, morton_order,  # noqa: E402
                                 nearest_by_distance, spherical)
from pcc.models.elic import ELiC, SENSOR_OFFSET_MM  # noqa: E402


def recall(cand: torch.Tensor, exact: np.ndarray) -> float:
    c = cand.cpu().numpy()
    hit = 0
    for j in range(exact.shape[1]):
        hit += (c == exact[:, j:j + 1]).any(1).sum()
    return hit / exact.size


def adjacent_ring_coverage(cand, el, az, lo, hi, az_tol) -> float:
    valid = cand >= 0
    ci = cand.clamp_min(0)
    d_el = (el[ci] - el[:, None]).abs() * 180 / math.pi
    d_az = (torch.remainder(az[ci] - az[:, None] + math.pi, 2 * math.pi) - math.pi).abs() * 180 / math.pi
    ok = valid & (d_el >= lo) & (d_el <= hi) & (d_az <= az_tol)
    return ok.any(1).float().mean().item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--posq", type=float, default=4)
    ap.add_argument("--levels", type=int, nargs="+", default=[11, 12, 13, 14, 15])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--ring-lo", type=float, default=0.2, help="min |d_elev| (deg) for 'adjacent ring'")
    ap.add_argument("--ring-hi", type=float, default=1.0, help="max |d_elev| (deg)")
    ap.add_argument("--az-tol", type=float, default=0.5, help="max |d_az| (deg)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for f in args.files:
        bxyz = frame_bxyz(f, args.posq, prequantized=False, device="cuda")
        levels = ELiC.build_hierarchy(bxyz)
        B = 2 + len(levels)
        for i, (x_C, _) in enumerate(levels):
            b = 2 + i
            if b not in args.levels:
                continue
            coords = x_C[:, 1:].contiguous()
            N = coords.shape[0]
            origin = torch.full((3,), SENSOR_OFFSET_MM / args.posq / 2 ** (B - b), device="cuda")
            exact = cKDTree(coords.cpu().numpy()).query(coords.cpu().numpy(), k=args.k + 1)[1][:, 1:]
            row = dict(file=Path(f).name, bitdepth=b, voxel_mm=args.posq * 2 ** (B - b), nodes=N)
            for W in (8, 16, 32):
                w0 = _window_from_order(torch.arange(N, device="cuda"), W)
                row[f"recall{args.k}_W{W}"] = recall(nearest_by_distance(coords, dedup_rows(w0), args.k)[0], exact)
                w1 = _window_from_order(morton_order(coords, shift=1), W)
                both = dedup_rows(torch.cat([w0, w1], 1))
                row[f"recall{args.k}_W{W}_shift"] = recall(nearest_by_distance(coords, both, args.k)[0], exact)
            _, az, el = spherical(coords, origin)
            for name, kw in (("local", dict(scan_window=0)), ("local+scan", dict(scan_window=8))):
                torch.cuda.synchronize()
                t = time.time()
                c = build_candidates(coords, origin, k_local=16, morton_window=16, **kw)
                torch.cuda.synchronize()
                row[f"ms_{name}"] = 1000 * (time.time() - t)
                row[f"adjring_{name}"] = adjacent_ring_coverage(c["cand"], el, az, args.ring_lo, args.ring_hi,
                                                                args.az_tol)
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    num = df.drop(columns=["file"]).groupby("bitdepth").mean()
    print(num.round(3).to_string())
    if args.out:
        df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
