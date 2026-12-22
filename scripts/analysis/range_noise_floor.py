"""How far are the lattice's bits on smooth surfaces from the sensor's noise floor? (2026-12-22, CPU, no model)

The range noise of KITTI's HDL-64E from stationary frame pairs: where the ground-truth relative pose between two
consecutive scans is below 5 mm / 0.03 deg, a surface seen by a laser at an azimuth is seen again by the same laser in
the next scan within half a firing (a laser's returns are ~0.18 deg apart: 2 lattice units). On smooth stretches of
the laser's chain (the range changes less than 1% between the return's two neighbours, as bit_breakdown's "smooth"
class), the next scan's return r0 is compared with this scan's local range line at its azimuth:

    a = (phi0 - phi_j) / (phi_j+1 - phi_j-1),   prediction = r_j + a (r_j+1 - r_j-1),   residual = r0 - prediction.

With four independent range noises of variance s^2 (angles fixed) the residual's noise variance is (2 + 2 a^2) s^2, so
each residual is divided by sqrt(2 + 2 a^2) before the robust spread (1.4826 MAD) per range band. (2026-12-22 15h
first version divided the band's spread by sqrt(1.5) - wrong for this predictor, ~15% too high; the review of
2026-12-22, section 6, ANA-0029. Both are printed.) --simulate checks the estimator on synthetic chains: independent
noise (it must return s), a static surface texture common to both scans (the pair measures only the part that changes
between scans - an intra coder cannot predict the static part either, so the estimate is a lower bound of what an
intra coder faces), and curvature.

The floor of the range symbol for a smooth return whose surface were known exactly: a Gaussian of that spread along the
ray cut at the ray's voxel crossings (posQ / sum |d_i| mm apart on average) - its entropy, averaged over the cells'
offset (and, as the first version, with a centred cell). An indication, not a bound of the coder: the decoder never
knows the surface (it has quantised neighbours), the stationary pairs are another population than the coded frames.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/range_noise_floor.py
  python scripts/analysis/range_noise_floor.py --simulate
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

BANDS = [(2, 5), (5, 10), (10, 20), (20, 40), (40, 80)]
FIRING = math.radians(0.1795)          # a laser's return spacing in azimuth (KITTI, ~2,005 per turn)


def gauss_bits(sigma_mm: float, delta_mm: float, offsets: int = 1) -> float:
    """Entropy (bits) of a Gaussian of sigma quantised into cells of width delta: offsets = 1 a centred cell, else the
    mean over that many cell offsets."""
    if sigma_mm <= 0:
        return 0.0
    hs = []
    for u in (np.arange(offsets) / offsets if offsets > 1 else [0.5]):
        k = np.arange(-4000, 4001)
        e = norm.cdf(((k + u - 1.0) * delta_mm) / sigma_mm)
        e2 = norm.cdf(((k + u) * delta_mm) / sigma_mm)
        p = e2 - e
        p = p[p > 1e-15]
        hs.append(float(-(p * np.log2(p)).sum()))
    return float(np.mean(hs))


def pair_residuals(phi1, r1, phi0, r0):
    """Smooth returns j of scan 1 paired with scan 0's nearest return of the same laser: (j, residual, a)."""
    o = np.argsort(phi1)
    phi1, r1 = phi1[o], r1[o]
    j = np.arange(1, len(r1) - 1)
    dphi = phi1[j + 1] - phi1[j - 1]
    ok = (dphi > 0) & (dphi < math.radians(0.45)) & (np.abs(r1[j + 1] - r1[j - 1]) < 0.01 * r1[j])
    j = j[ok]
    o0 = np.argsort(phi0)
    p0s, r0s = phi0[o0], r0[o0]
    t = np.clip(np.searchsorted(p0s, phi1[j]), 1, len(p0s) - 1)
    t = np.where(np.abs(p0s[t] - phi1[j]) < np.abs(p0s[t - 1] - phi1[j]), t, t - 1)
    near = np.abs(p0s[t] - phi1[j]) < math.radians(0.09)
    j, t = j[near], t[near]
    a = (p0s[t] - phi1[j]) / (phi1[j + 1] - phi1[j - 1])
    pred = r1[j] + a * (r1[j + 1] - r1[j - 1])
    return o[j], r0s[t] - pred, a


def spread(v: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def simulate():
    """The estimator on synthetic chains (mm): range R(phi) of a smooth surface, two scans with random firing phases."""
    rng = np.random.default_rng(1)
    phi = np.arange(0, 2 * math.pi, FIRING)
    print("simulated chains (10 m, 20 lasers x 30 pairs): true per-scan noise -> estimate (the fixed one / the first "
          "version's sqrt(1.5))")
    for s_dyn, s_stat, curv in [(5, 0, 0), (10, 0, 0), (15, 0, 0), (10, 0, 2e-3), (10, 5, 0), (10, 10, 0)]:
        est_new, est_old = [], []
        for _ in range(600):
            R0 = 10.0
            k1 = rng.uniform(2, 6)
            base = lambda p: R0 * (1 + curv * np.sin(k1 * p))
            tex_k = rng.normal(size=8)
            tex = lambda p: s_stat / 1000.0 * (np.sin(300 * p + tex_k[0]) + np.sin(731 * p + tex_k[1])) / math.sqrt(1.0)
            p1 = phi + rng.uniform(0, FIRING)
            p0 = phi + rng.uniform(0, FIRING)
            r1 = base(p1) + tex(p1) + rng.normal(0, s_dyn / 1000.0, len(p1))
            r0 = base(p0) + tex(p0) + rng.normal(0, s_dyn / 1000.0, len(p0))
            _, res, a = pair_residuals(p1, r1, p0, r0)
            est_new.append(res / np.sqrt(2 + 2 * a * a))
            est_old.append(res)
        e_new = spread(np.concatenate(est_new)) * 1000
        e_old = spread(np.concatenate(est_old)) * 1000 / math.sqrt(1.5)
        print(f"  dynamic {s_dyn:4.1f} mm, static texture {s_stat:4.1f} mm, curvature {curv:g}: estimate {e_new:5.2f} mm "
              f"(first version {e_old:5.2f} mm)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "09", "10"])
    ap.add_argument("--max-pairs", type=int, default=40)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--out", default="outputs/runs/ANA-HB215/range_noise_floor.json")
    a = ap.parse_args()
    if a.simulate:
        simulate()
        return
    from pcc.lattice.data import read_lattice, rel_pose
    res = {f"{lo}-{hi}": [] for lo, hi in BANDS}
    raw = {f"{lo}-{hi}": [] for lo, hi in BANDS}
    sumd = []
    pairs, used = 0, []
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
            used.append(f"{seq}/{i:06d}")
            for k in np.unique(l1):
                a1, a0 = x1[l1 == k], x0[l0 == k]
                if len(a1) < 50 or len(a0) < 50:
                    continue
                phi1, r1 = np.arctan2(a1[:, 1], a1[:, 0]), np.linalg.norm(a1, axis=1)
                phi0, r0 = np.arctan2(a0[:, 1], a0[:, 0]), np.linalg.norm(a0, axis=1)
                jj, rr, aa = pair_residuals(phi1, r1, phi0, r0)
                rj = r1[jj]
                dirs = a1[jj] / rj[:, None]
                for lo, hi in BANDS:
                    mm = (rj >= lo) & (rj < hi)
                    res[f"{lo}-{hi}"].append(1000.0 * rr[mm] / np.sqrt(2 + 2 * aa[mm] ** 2))
                    raw[f"{lo}-{hi}"].append(1000.0 * rr[mm])
                sumd.append(np.abs(dirs).sum(1))
            print(f"{seq}/{i:06d}: stationary pair {pairs}", flush=True)
        if pairs >= a.max_pairs:
            break
    sd = float(np.median(np.concatenate(sumd)))
    out = dict(pairs=pairs, frames=used, sum_abs_dir=sd, bands={})
    print(f"\n{pairs} stationary pairs ({', '.join(sorted({u[:2] for u in used}))}); median sum |d_i| of the rays {sd:.2f}")
    for key in res:
        v = np.concatenate(res[key]) if res[key] else np.zeros(0)
        if len(v) < 100:
            continue
        w = np.concatenate(raw[key])
        sig = spread(v)
        row = dict(n=int(len(v)), resid_mad_mm=spread(w), noise_mm=sig, noise_first_version_mm=spread(w) / math.sqrt(1.5),
                   floor_bits={str(q): gauss_bits(sig, q / sd, offsets=16) for q in (4, 8, 16, 32, 64)},
                   floor_bits_centred={str(q): gauss_bits(sig, q / sd) for q in (4, 8, 16, 32, 64)})
        out["bands"][key] = row
        fl = " / ".join(f"{row['floor_bits'][str(q)]:.2f}" for q in (4, 16, 64))
        print(f"  {key:>6} m: {len(v):8d} pairs, residual {row['resid_mad_mm']:.1f} mm, noise {sig:.1f} mm "
              f"(first version {row['noise_first_version_mm']:.1f}) -> floor {fl} bits (posQ 4 / 16 / 64, cell offsets averaged)")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
