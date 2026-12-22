"""HB-219 first pass (2026-12-22): the hybrid's bottom lasers as voxel chains with the ring above as context.

At coarse rates the hybrid gives the bottom lasers to the octree, which is 2.2-2.5 times cheaper there than the lattice
(posQ 64, lasers 48-63: 0.55-0.61 vs 1.34-1.39 bits per return; dev, 0254 / 0202 estimates, laser_split_sectors.py
files). Part of the lattice's cost is information the voxel set does not need: which firings returned (the steps) and
how many consecutive returns share a voxel. HB-197 coded each laser's chain of distinct voxels (no steps, no per-return
ranges) and lost on the whole scan because 35-46% of the transitions were jumps (far returns are sparser than the
voxels). The bottom lasers see near ground and near objects, where the chain is mostly connected. Here, for the lasers
>= L only, the code length of each chain's transitions under adaptive count tables learnt on training frames (as
HB-197), with three contexts:
  (a) HB-197's: the sweep octant and the previous transition;
  (b) the previous transition and the transition of the ring above (the chain of laser k - 1 at the nearest azimuth,
      decoded first: the acquisition graph's vertical edge);
  (c) (b) + the offset of this voxel from the ring above's voxel at that azimuth (clipped to +-2 per axis, along the
      radial direction only: the ring spacing).
Jumps (|D|inf > 1) as HB-197 (escape + a crude size code), each chain's start voxel 36 bits. Reported per return of the
part, per distinct voxel of the part (cross-chain revisits are coded again), next to the octree's bits per return on
the same lasers from the laser_split_sectors.py files (0202, dev, the same frames' stride where available).

  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/voxel_chain_bottom.py --posq 64 32 --low 48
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
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.sensor import read_lattice  # noqa: E402
from voxel_chain_firstpass import jump_bits, octant  # noqa: E402

OFF_MM = 131072.0
NONE = 28


def chains(path: str, posq: float, low: int):
    """Per laser >= low: the chain of distinct consecutive voxels (firing order) and each voxel's azimuth."""
    xyz, laser = read_lattice(path)
    v = np.round((xyz * 1000.0 + OFF_MM) / posq).astype(np.int64)
    out = {}
    for k in range(low - 1, int(laser.max()) + 1):            # low - 1: the ring above the part (context only)
        vk = v[laser == k]
        if len(vk) == 0:
            continue
        keep = np.r_[True, np.any(vk[1:] != vk[:-1], axis=1)]
        c = vk[keep]
        cen = c * posq - OFF_MM
        out[k] = (c, np.arctan2(cen[:, 1], cen[:, 0]))
    sel = laser >= low
    return out, int(sel.sum()), len(np.unique(v[sel], axis=0))


def tclass(d: np.ndarray) -> int:
    return int((d[0] + 1) * 9 + (d[1] + 1) * 3 + (d[2] + 1)) if np.abs(d).max() <= 1 else 27


def radial_offset(vc: np.ndarray, va: np.ndarray, posq: float) -> int:
    """This voxel's offset from the ring above's voxel, along the horizontal radial direction, in voxels (clipped)."""
    c, a = vc * posq - OFF_MM, va * posq - OFF_MM
    r = math.hypot(c[0], c[1])
    if r < 1e-6:
        return 0
    u = np.array([c[0] / r, c[1] / r])
    return int(np.clip(np.round(((c[:2] - a[:2]) @ u) / posq), -2, 2))


def symbols(ch: dict, posq: float, low: int):
    """(context a, context b, context c, symbol) per transition of the part's chains; jumps; starts."""
    out, jumps, starts = [], [], 0
    for k, (c, az) in ch.items():
        if k < low:
            continue
        starts += 1
        above = ch.get(k - 1)
        if above is not None:
            ca, aa = above
            order = np.argsort(aa)
            aa_s, idx_s = aa[order], order
        prev = 13
        for i in range(len(c) - 1):
            d = c[i + 1] - c[i]
            s = tclass(d)
            da, off = NONE, 0
            if above is not None and len(ca) > 1:
                j = int(np.searchsorted(aa_s, az[i]))
                j = idx_s[min(max(j, 0), len(aa_s) - 1)]
                if j + 1 < len(ca):
                    da = tclass(ca[j + 1] - ca[j])
                off = radial_offset(c[i], ca[j], posq)
            out.append(((octant(c[i], posq), prev), (prev, da), (prev, da, off), s))
            if s == 27:
                jumps.append(d)
            prev = s
    return out, jumps, starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posq", nargs="*", type=float, default=[64.0, 32.0])
    ap.add_argument("--low", type=int, nargs="*", default=[48, 32])
    ap.add_argument("--train", nargs="*", default=["00", "05"])
    ap.add_argument("--train-stride", type=int, default=200)
    ap.add_argument("--dev-stride", type=int, default=400)
    a = ap.parse_args()
    root = ROOT / "data/semantickitti"
    tr = [str(f) for f in lidar.semantickitti_files(root, a.train, a.train_stride)]
    dv = [str(f) for f in lidar.semantickitti_files(root, ["08"], a.dev_stride)]
    for low in a.low:
        for q in a.posq:
            cnt = [defaultdict(lambda: np.ones(28)) for _ in range(3)]
            for f in tr:
                ch, _, _ = chains(f, q, low)
                syms, _, _ = symbols(ch, q, low)
                for *ctx, s in syms:
                    for m in range(3):
                        cnt[m][ctx[m]][s] += 1
            bits = np.zeros(3)
            b_jump = b_start = 0.0
            n_ret = n_vox = n_chain = n_tr = n_j = 0
            for f in dv:
                ch, nr, nv = chains(f, q, low)
                syms, jumps, starts = symbols(ch, q, low)
                for *ctx, s in syms:
                    for m in range(3):
                        c = cnt[m][ctx[m]]
                        bits[m] += -math.log2(c[s] / c.sum())
                b_jump += sum(jump_bits(d, q) for d in jumps)
                b_start += starts * 36.0
                n_ret += nr
                n_vox += nv
                n_chain += sum(len(c) for k, (c, _) in ch.items() if k >= low)
                n_tr += len(syms)
                n_j += len(jumps)
            extra = b_jump + b_start
            print(f"lasers >= {low}, posQ {q:g} ({len(dv)} dev frames, tables from {len(tr)}): {n_ret} returns, "
                  f"{n_vox} distinct voxels ({n_vox / n_ret:.3f} per return), chain voxels {n_chain} "
                  f"(revisits {1 - n_vox / n_chain:.1%}), jumps {n_j / max(n_tr, 1):.1%} of the transitions", flush=True)
            for m, name in enumerate(("a: octant + prev", "b: prev + ring above", "c: b + radial offset")):
                tot = bits[m] + extra
                print(f"   {name:22s}: {tot / n_ret:.3f} bits/return = {tot / n_vox:.3f} bits/voxel "
                      f"(transitions {bits[m] / n_ret:.3f}, jumps {b_jump / n_ret:.3f}, starts {b_start / n_ret:.3f})",
                      flush=True)


if __name__ == "__main__":
    main()
