"""HB-197 (2026-12-19): the acquisition graph contracted to voxels - each laser's sweep as its chain of distinct voxels.

Lossless at posQ needs only the voxel set. The lattice sends every return (its step class, its voxel along the ray and
the lateral correction); at coarse rates several consecutive returns of a laser share a voxel. Here each laser's
returns (firing order) are collapsed to the chain of distinct consecutive voxels, and the chain is coded by its
transitions D = V(i+1) - V(i) (a contour / chain code along the sweep; the decoder needs no steps, no per-return
ranges). First pass, no learning: the code length of D under
  (a) an adaptive frequency model per context (count tables learnt on the training frames, then frozen),
      context = (sweep direction octant from the decoded voxel's azimuth, the previous transition class);
  (b) the same for the start voxel of each laser and for jumps (|D|inf > 1): escape + the jump coded as the range
      along the ray at the voxel's azimuth (a Laplace code on the range change in voxels) and the azimuth gap.
Reported per input point (bpp) next to the number of distinct voxels, the cross-laser duplicates and the lattice /
octree rates of the same frames (given on the command line, not measured here). Training frames fit the tables
(00, 05 every 200th); dev frames (08 every 400th) are scored.

  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/voxel_chain_firstpass.py --posq 64 32
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.sensor import read_lattice  # noqa: E402

OFF_MM = 131072.0


def chains(path: str, posq: float):
    xyz, laser = read_lattice(path)
    v = np.round((xyz * 1000.0 + OFF_MM) / posq).astype(np.int64)
    out = []
    for k in range(int(laser.max()) + 1):
        vk = v[laser == k]
        if len(vk) == 0:
            out.append(np.zeros((0, 3), dtype=np.int64))
            continue
        keep = np.r_[True, np.any(vk[1:] != vk[:-1], axis=1)]
        out.append(vk[keep])
    return out, len(xyz), v


def octant(vox: np.ndarray, posq: float) -> int:
    """Sweep direction class from the decoded voxel's azimuth (8 sectors)."""
    c = vox * posq - OFF_MM
    phi = math.atan2(c[1], c[0])
    return int(((phi + math.pi) / (2 * math.pi)) * 8) % 8


def symbols(ch: list[np.ndarray], posq: float):
    """Per laser: (context, symbol) for the adjacent transitions; jumps listed separately."""
    adj, jumps, starts = [], [], 0
    for c in ch:
        if len(c) == 0:
            continue
        starts += 1
        prev = 13                                    # "no previous transition"
        for i in range(len(c) - 1):
            d = c[i + 1] - c[i]
            if np.abs(d).max() <= 1:
                s = int((d[0] + 1) * 9 + (d[1] + 1) * 3 + (d[2] + 1))
                adj.append(((octant(c[i], posq), prev), s))
                prev = s
            else:
                adj.append(((octant(c[i], posq), prev), 27))          # escape
                jumps.append(d)
                prev = 27
    return adj, jumps, starts


def jump_bits(d: np.ndarray, posq: float) -> float:
    """A jump coded as its Chebyshev size class (Elias-gamma) + the offset inside the box shell (uniform) - crude."""
    m = int(np.abs(d).max())
    shell = (2 * m + 1) ** 3 - (2 * m - 1) ** 3
    return 2 * math.floor(math.log2(m)) + 1 + math.log2(shell)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posq", nargs="*", type=float, default=[64.0, 32.0])
    ap.add_argument("--train", nargs="*", default=["00", "05"])
    ap.add_argument("--train-stride", type=int, default=200)
    ap.add_argument("--dev-stride", type=int, default=400)
    a = ap.parse_args()
    root = ROOT / "data/semantickitti"
    tr = [str(f) for f in lidar.semantickitti_files(root, a.train, a.train_stride)]
    dv = [str(f) for f in lidar.semantickitti_files(root, ["08"], a.dev_stride)]
    for q in a.posq:
        cnt = defaultdict(lambda: np.ones(28))                 # add-one counts per context
        for f in tr:
            ch, _, _ = chains(f, q)
            adj, _, _ = symbols(ch, q)
            for ctx, s in adj:
                cnt[ctx][s] += 1
        tot_bits = tot_pts = tot_vox = tot_chain = tot_dup = 0.0
        bits_adj = bits_jump = bits_start = 0.0
        n_adj = n_jump = 0
        for f in dv:
            ch, n, v = chains(f, q)
            adj, jumps, starts = symbols(ch, q)
            b_adj = 0.0
            for ctx, s in adj:
                c = cnt[ctx]
                b_adj += -math.log2(c[s] / c.sum())
            b_jump = sum(jump_bits(d, q) for d in jumps)
            b_start = starts * 3 * 12.0                          # a start voxel: 3 x 12 bits (crude)
            uniq = len(np.unique(v, axis=0))
            nchain = sum(len(c) for c in ch)
            tot_bits += b_adj + b_jump + b_start
            bits_adj += b_adj
            bits_jump += b_jump
            bits_start += b_start
            tot_pts += n
            tot_vox += uniq
            tot_chain += nchain
            tot_dup += nchain - uniq
            n_adj += len(adj)
            n_jump += len(jumps)
        print(f"posQ {q:g} ({len(dv)} dev frames, tables from {len(tr)} training frames): "
              f"{tot_bits / tot_pts:.4f} bpp = transitions {bits_adj / tot_pts:.4f} + jumps {bits_jump / tot_pts:.4f} "
              f"+ starts {bits_start / tot_pts:.4f}; distinct voxels / points {tot_vox / tot_pts:.3f}, chain voxels / "
              f"points {tot_chain / tot_pts:.3f} (cross-laser and revisits {tot_dup / tot_chain:.1%}), "
              f"{bits_adj / max(n_adj, 1):.2f} bits per transition, jumps {n_jump / max(n_adj, 1):.1%} of transitions",
              flush=True)


if __name__ == "__main__":
    main()
