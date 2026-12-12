"""Ford (MPEG CTC, vox1mm; the 30-frame samples of the SparsePCGC test data) as a third data set, first pass (2026-12-12,
CPU): can the lattice coder read it, and how does the KITTI-trained lattice model's estimate compare with the best G-PCC
octree (IDCM 1) on the same frames at the trained rates?

The vox1mm files are not in the acquisition order (the voxelisation reordered the points). Lasers come from the
elevation (64 clusters), laser 0 = the highest (the lattice convention); within a laser the points are sorted by azimuth
(one sweep from -pi). As KITTI (pcc.lattice.data.frame_inputs): u = cumulative 0.09-deg units of the
azimuth steps, th0 = the laser's first azimuth; the cones (a, c) per laser by a robust line fit z = a r + c; no motion
model (m = 0: the raw Ford sweeps are not de-skewed). Points within 2 m of the sensor (the car, zero returns at the
origin) are reported but coded as they are (the protocol keeps every point).

  nice -n 19 env OMP_NUM_THREADS=2 python scripts/analysis/ford_firstpass.py --seq 02 --frames 5 --posq 4 16
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.lattice.context import UNIT, build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import load_config, load_fb_base, make_model, with_feedback  # noqa: E402

FORD = Path("/dpl/sparsepcgc/testdata/Ford")


def read_ply(path: Path) -> np.ndarray:
    with open(path) as fh:
        n_head = 0
        for line in fh:
            n_head += 1
            if line.strip().startswith("end_header"):
                break
    return np.loadtxt(path, skiprows=n_head, usecols=(0, 1, 2)) / 1000.0           # mm -> m


def lasers_by_elevation(xyz: np.ndarray, n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Laser index (0 = highest) per point; -1 within 2 m. Each laser is a line z = a_k r + c_k in the (horizontal range,
    height) plane (its cone): the 64 lines are the peaks of a Hough transform over (a, c) (points beyond 3 m vote
    c = z - a r on a 0.02-deg grid of a), then every point goes to the nearest line (vertical distance). Elevation
    clusters alone mix neighbouring rings near the sensor (an apex offset c moves a ring's elevation by c / r)."""
    from scipy.ndimage import maximum_filter
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    z = xyz[:, 2]
    ok = r > 3.0
    rr, zz = r[ok], z[ok]
    a_grid = np.tan(np.radians(np.arange(-26.0, 3.0, 0.02)))
    c_edges = np.arange(-0.6, 0.6, 0.004)
    sub = np.random.default_rng(0).choice(len(rr), min(len(rr), 40000), replace=False)
    H = np.stack([np.histogram(zz[sub] - a * rr[sub], bins=c_edges)[0] for a in a_grid]).astype(np.float64)
    mx = maximum_filter(H, size=(9, 9))
    cand = np.argwhere((H == mx) & (H > 30))
    top = cand[np.argsort(-H[cand[:, 0], cand[:, 1]])[:n]]
    a_k = a_grid[top[:, 0]]
    c_k = 0.5 * (c_edges[top[:, 1]] + c_edges[top[:, 1] + 1])
    o = np.argsort(-a_k)
    a_k, c_k = a_k[o], c_k[o]
    lab = np.abs(z[:, None] - (a_k[None, :] * r[:, None] + c_k[None, :])).argmin(1)
    lab = np.where(r > 2.0, lab, -1)
    return lab, np.degrees(np.arctan(a_k))


def frame_inputs(xyz: np.ndarray) -> dict:
    lab, centres = lasers_by_elevation(xyz)
    keep = lab >= 0
    idx_all = np.arange(len(xyz))[keep]
    lab = lab[keep]
    # the vox1mm files are not in the firing order (the voxelisation reordered them: within a laser the file order
    # jumps by 0.03-0.24 rad): each laser's points are sorted by azimuth instead (one sweep, cut at azimuth -pi; the
    # voxel-lossless condition does not keep the order)
    azi = np.arctan2(xyz[idx_all, 1], xyz[idx_all, 0])
    o = np.lexsort((azi, lab))                                                       # laser, then azimuth
    p = xyz[idx_all[o]]
    laser = lab[o].astype(np.int64)
    th = np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * np.pi)
    u = np.zeros(len(p))
    th0 = np.zeros(len(p))
    a = np.zeros(64)
    c = np.zeros(64)
    for k in range(64):
        s = np.where(laser == k)[0]
        if len(s) == 0:
            continue
        tk = np.unwrap(th[s])
        n_ = np.maximum(np.round(np.abs(np.diff(tk)) / UNIT), 1)
        u[s] = np.r_[0, np.cumsum(n_)]
        th0[s] = np.angle(np.exp(1j * tk[0]))
        rr = np.hypot(p[s, 0], p[s, 1])
        A = np.stack([rr, np.ones_like(rr)], 1)
        coef = np.linalg.lstsq(A, p[s, 2], rcond=None)[0]
        for _ in range(3):                                                           # robust refit
            res = np.abs(p[s, 2] - A @ coef)
            w = res < max(3 * np.median(res), 0.02)
            coef = np.linalg.lstsq(A[w], p[s, 2][w], rcond=None)[0]
        a[k], c[k] = coef
    d = dict(p=p, laser=laser, u=u, th0=th0, m=np.zeros((len(p), 6)), a=a[laser], c=c[laser])
    d["fid"] = np.zeros(len(p), dtype=np.int64)
    return d, int((~keep).sum()), centres


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0192")
    ap.add_argument("--seq", default="02")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{args.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(args.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), args.device) if cfg["model"].get("fb_base") else None
    files = sorted((FORD / f"Ford_{args.seq}_q_1mm").glob("*.ply"))
    files = files[:: max(1, len(files) // args.frames)][: args.frames]
    rows = []
    for f in files:
        xyz = read_ply(f)
        d, n_near, centres = frame_inputs(xyz)
        b = collate([{k: torch.from_numpy(np.asarray(v)) for k, v in d.items()}])
        b = {k: v.to(args.device) for k, v in b.items()}
        n_all = len(xyz)
        row = dict(file=f.name, n=n_all, near=n_near, lasers=len(centres))
        with torch.no_grad():
            for q in args.posq:
                bits = model(with_feedback(build_context(b, q, **kw), fb, b, q, kw)).double()
                row[f"q{q:g}_lattice_bpp_coded_points"] = float(bits.sum()) / n_all
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
