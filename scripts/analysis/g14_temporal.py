"""G14 first pass (ADR-0013): does the previous scan, moved into the current scan's frame, predict the current ranges
better than the current scan's own neighbours?

The previous scan is decoded (voxel centres) and moved by the ego-motion (KITTI odometry ground-truth poses here; a
codec would send the relative pose, 6 numbers per frame). For every current point (exact ray as in ANA-0009), the
previous points within an angular tolerance of its ray (azimuth, elevation) give a temporal prediction: the range of the
nearest one (in angle) projected on the ray. Bits: e = round((r - prediction) / dr), exact adaptive coder.
  intra : previous firing of the same laser (L1, the best learning-free predictor, ANA-0012)
  temp  : ray-plane intersection with the previous points around the ray (decodable: found by angle), else L1
  avg   : mean of temporal and L1 where both exist and agree within 10 cm, else L1
  ctx   : L1 prediction coded with the binned difference (temporal - L1) as context (lets the coder use both)

  python scripts/analysis/g14_temporal.py --frames 10 --stride 400 --posq 4 16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.lattice.sensor import read_lattice  # noqa: E402
from ray_model import adaptive_bits  # noqa: E402

OFF_MM = 131072.0


def load_calib(seq: str) -> np.ndarray:
    for line in (ROOT / "data/semantickitti/sequences" / seq / "calib.txt").read_text().splitlines():
        if line.startswith("Tr:"):
            Tr = np.array([float(v) for v in line.split()[1:]]).reshape(3, 4)
            return np.vstack([Tr, [0, 0, 0, 1]])
    raise ValueError("no Tr")


def load_poses(seq: str) -> np.ndarray:
    P = np.loadtxt(ROOT / "data/kitti_poses" / f"{seq}.txt").reshape(-1, 3, 4)
    return np.concatenate([P, np.tile([[[0, 0, 0, 1]]], (len(P), 1, 1))], 1)


def code_bits(e, act):
    esc = np.abs(e) > 512
    return adaptive_bits(np.where(esc, 513, e), act) + 14.0 * esc.mean()


def frame(seq, t, posq, Tr, poses, tol):
    files = sorted((ROOT / "data/semantickitti/sequences" / seq / "velodyne").glob("*.bin"))
    p, laser = read_lattice(str(files[t]))
    pp, _ = read_lattice(str(files[t - 1]))
    # previous scan decoded (voxel centres), moved into the current velodyne frame
    vprev = np.round((pp * 1000 + OFF_MM) / posq)
    cprev = (vprev * posq - OFF_MM) / 1000.0
    T = np.linalg.inv(Tr) @ np.linalg.inv(poses[t]) @ poses[t - 1] @ Tr
    cprev = cprev @ T[:3, :3].T + T[:3, 3]
    N = len(p)
    r = np.linalg.norm(p, axis=1)
    u = p / r[:, None]
    dr = (posq / 1000.0) / np.abs(u).sum(1)
    vox = np.round((p * 1000 + OFF_MM) / posq)
    rd = np.linalg.norm((vox * posq - OFF_MM) / 1000.0, axis=1)
    ar = np.arange(N)
    okL1 = (ar > 0) & (laser[np.maximum(ar - 1, 0)] == laser)
    rL1 = np.where(okL1, rd[np.maximum(ar - 1, 0)], 10.0)
    # angular neighbours in the previous scan
    def ang(x):
        rr = np.linalg.norm(x, axis=1)
        return np.c_[np.arctan2(x[:, 1], x[:, 0]), np.arcsin(np.clip(x[:, 2] / rr, -1, 1))], rr
    a_prev, r_prev = ang(cprev)
    a_cur, _ = ang(p)
    dist, idx = cKDTree(a_prev).query(a_cur, k=6)       # previous points around the current ray (decodable)
    have = dist[:, 2] < tol                             # at least 3 within the tolerance
    Q = cprev[idx]                                      # (N, 6, 3)
    mu = Q.mean(1)
    X = Q - mu[:, None, :]
    ev, evec = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))
    nrm = evec[:, :, 0]
    den = (nrm * u).sum(1)
    rplane = (nrm * mu).sum(1) / np.where(np.abs(den) > 1e-9, den, 1e-9)
    near = (Q[:, 0] * u).sum(1)                         # nearest (in angle) projected on the ray
    okp = have & (np.abs(den) > 0.15) & (rplane > 0.5) & (rplane < 150) & (np.abs(rplane - near) < 0.5)
    rT = np.where(okp, rplane, np.where(have, near, rL1))
    both = okL1 & okp & (np.abs(rT - rL1) < 0.1)
    rAvg = np.where(both, 0.5 * (rT + rL1), rL1)
    act = np.clip(np.floor(np.log2(np.abs(rT - rL1) / 0.01 + 1)), 0, 8).astype(int) * 2 + okp.astype(int)
    out = {}
    out["intra"] = code_bits(np.round((r - rL1) / dr).astype(np.int64), np.zeros(N, dtype=int))
    out["temp"] = code_bits(np.round((r - rT) / dr).astype(np.int64), okp.astype(int))
    out["avg"] = code_bits(np.round((r - rAvg) / dr).astype(np.int64), both.astype(int))
    out["ctx"] = code_bits(np.round((r - rL1) / dr).astype(np.int64), act)
    out["avg_ctx"] = code_bits(np.round((r - rAvg) / dr).astype(np.int64), act)
    out["have"] = float(okp.mean())
    out["both"] = float(both.mean())
    out["med_abs_err_temp_mm"] = float(np.median(np.abs(r - rT)[okp]) * 1000)
    out["med_abs_err_intra_mm"] = float(np.median(np.abs(r - rL1)[okL1]) * 1000)
    out["med_abs_err_avg_mm"] = float(np.median(np.abs(r - rAvg)[both]) * 1000)
    out["med_abs_err_intra_on_both_mm"] = float(np.median(np.abs(r - rL1)[both]) * 1000)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0])
    ap.add_argument("--tol", type=float, default=4e-3, help="angular tolerance of the 3rd nearest previous point (rad)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    Tr, poses = load_calib(args.seq), load_poses(args.seq)
    ts = list(range(1, 4071, args.stride))[: args.frames]
    summ = {}
    for q in args.posq:
        rows = [frame(args.seq, t, q, Tr, poses, args.tol) for t in ts]
        summ[f"{q:g}"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(f"posQ {q:g}:", json.dumps({k: round(v, 3) for k, v in summ[f'{q:g}'].items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
