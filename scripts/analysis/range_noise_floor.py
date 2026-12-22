"""How far are the lattice's bits on smooth surfaces from the sensor's noise floor? (2026-12-22, CPU, no model)

The range noise of KITTI's HDL-64E from stationary frame pairs: where the ground-truth relative pose between two
consecutive scans is below 5 mm / 0.03 deg, a surface seen by a laser at an azimuth is seen again by the same laser in
the next scan within half a firing (a laser's returns are ~0.18 deg apart: 2 lattice units). On smooth stretches of the laser's chain (the range changes less than
1% between the return's two neighbours, as bit_breakdown's "smooth" class), the next scan's return is compared with
this scan's local range line (the two neighbours' slope over azimuth) at its azimuth; the residuals' robust spread
(1.4826 MAD) / sqrt(1 + 1/2) is the per-return noise (the line from two noisy neighbours adds half a variance).

The floor of the range symbol for a smooth return whose surface were known exactly: a Gaussian of that spread along the
ray, cut at the ray's voxel crossings (posQ / sum |d_i| mm apart on average) - its entropy. Printed per range band
next to the noise.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/range_noise_floor.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.data import read_lattice, rel_pose  # noqa: E402

BANDS = [(2, 5), (5, 10), (10, 20), (20, 40), (40, 80)]


def gauss_bits(sigma_mm: float, delta_mm: float) -> float:
    """Entropy (bits) of a Gaussian of sigma quantised into cells of width delta (numerically)."""
    if sigma_mm <= 0:
        return 0.0
    x = (np.arange(-4000, 4001) + 0.5) * delta_mm
    from math import erf
    e = np.array([erf(v / (sigma_mm * math.sqrt(2))) for v in np.r_[x - delta_mm, x[-1:]]])
    p = np.diff(e) / 2.0
    p = p[p > 1e-15]
    return float(-(p * np.log2(p)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "09", "10"])
    ap.add_argument("--max-pairs", type=int, default=40)
    ap.add_argument("--out", default="outputs/runs/ANA-HB215/range_noise_floor.json")
    a = ap.parse_args()
    res = {f"{lo}-{hi}": [] for lo, hi in BANDS}
    sumd = []
    pairs = 0
    for seq in a.seqs:
        d = ROOT / "data/semantickitti/sequences" / seq / "velodyne"
        n = len(list(d.glob("*.bin")))
        for i in range(1, n):
            if pairs >= a.max_pairs:
                break
            f = str(d / f"{i:06d}.bin")
            T = rel_pose(f)
            if T is None:
                continue
            ang = math.acos(max(-1.0, min(1.0, (np.trace(T[:3, :3]) - 1) / 2)))
            if np.linalg.norm(T[:3, 3]) > 0.005 or ang > math.radians(0.03):
                continue
            x1, l1 = read_lattice(f)
            x0, l0 = read_lattice(str(d / f"{i - 1:06d}.bin"))
            pairs += 1
            for k in np.unique(l1):
                a1, a0 = x1[l1 == k], x0[l0 == k]
                if len(a1) < 50 or len(a0) < 50:
                    continue
                phi1, r1 = np.arctan2(a1[:, 1], a1[:, 0]), np.linalg.norm(a1, axis=1)
                phi0, r0 = np.arctan2(a0[:, 1], a0[:, 0]), np.linalg.norm(a0, axis=1)
                o = np.argsort(phi1)
                phi1, r1, a1s = phi1[o], r1[o], a1[o]
                # smooth interior returns of this scan: neighbours within 2 firings, range change < 1%
                j = np.arange(1, len(r1) - 1)
                dphi = phi1[j + 1] - phi1[j - 1]
                ok = (dphi > 0) & (dphi < math.radians(0.45)) & (np.abs(r1[j + 1] - r1[j - 1]) < 0.01 * r1[j])
                j = j[ok]
                # the previous scan's return of the same laser nearest in azimuth (within half a firing)
                o0 = np.argsort(phi0)
                p0s, r0s = phi0[o0], r0[o0]
                t = np.clip(np.searchsorted(p0s, phi1[j]), 1, len(p0s) - 1)
                t = np.where(np.abs(p0s[t] - phi1[j]) < np.abs(p0s[t - 1] - phi1[j]), t, t - 1)
                near = np.abs(p0s[t] - phi1[j]) < math.radians(0.09)
                j, t = j[near], t[near]
                slope = (r1[j + 1] - r1[j - 1]) / (phi1[j + 1] - phi1[j - 1])
                pred = r1[j] + slope * (p0s[t] - phi1[j])
                resid = (r0s[t] - pred) * 1000.0                                   # mm
                dirs = a1s[j] / r1[j][:, None]
                for lo, hi in BANDS:
                    mm = (r1[j] >= lo) & (r1[j] < hi)
                    res[f"{lo}-{hi}"].append(resid[mm])
                sumd.append(np.abs(dirs).sum(1))
            print(f"{seq}/{i:06d}: stationary pair {pairs}", flush=True)
        if pairs >= a.max_pairs:
            break
    sd = float(np.median(np.concatenate(sumd)))
    out = dict(pairs=pairs, sum_abs_dir=sd, bands={})
    print(f"\n{pairs} stationary pairs; median sum |d_i| of the rays {sd:.2f}")
    for key, v in res.items():
        v = np.concatenate(v) if v else np.zeros(0)
        if len(v) < 100:
            continue
        mad = 1.4826 * np.median(np.abs(v - np.median(v)))
        sig = mad / math.sqrt(1.5)
        row = dict(n=int(len(v)), resid_mad_mm=float(mad), noise_mm=float(sig),
                   floor_bits={str(q): gauss_bits(sig, q / sd) for q in (4, 8, 16, 32, 64)})
        out["bands"][key] = row
        fl = " / ".join(f"{row['floor_bits'][str(q)]:.2f}" for q in (4, 16, 64))
        print(f"  {key:>6} m: {len(v):8d} pairs, residual {mad:.1f} mm, noise {sig:.1f} mm -> floor {fl} bits "
              f"(posQ 4 / 16 / 64)")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
