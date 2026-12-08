"""First pass (2026-12-08): more than the previous scan as decoder-side reference for the lattice coder.

Top-down sources: SLAM (a map built from many past scans, ray-cast into the current view) and video coding
(hierarchical-B: a scan coded after both its past and its future neighbour). Bottom-up reason: edges (21% of points,
35% of bits) and far points are where the current scan's neighbours fail; one previous scan leaves disocclusion holes.

For each current point (seq 08), the reference scans are moved into the current velodyne frame with the KITTI poses
(a stand-in for 6 numbers per scan of side information). Candidates: reference points whose direction from the sensor
origin is within (+-0.15 deg azimuth, +-0.3 deg elevation) of the current point. Reported per reference set and per
point class (smooth / mid / edge from the previous firing of the same laser, far > 40 m):
  - usable: any candidate;
  - oracle: the best candidate's range error (diagnostic only: it uses the truth to choose);
  - first surface: the nearest candidate's range (decoder-computable) error;
  - nearest direction: the candidate with the smallest angular distance (decoder-computable) - the fair measure,
    since the oracle improves with the number of candidates by chance alone; and whether it is good where the
    current scan's previous firing (L1) is not (complementary information);
  - the number of candidates in the window.

  source env/activate.sh
  python scripts/analysis/temporal_map_firstpass.py --frames 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.sensor import read_lattice  # noqa: E402

DAZ = np.radians(0.1)
DEL = np.radians(0.2)
TOL_AZ = np.radians(0.15)
TOL_EL = np.radians(0.3)
CAP = 12   # candidates looked at per cell


def poses(seq: str):
    P = np.loadtxt(ROOT / "data" / "kitti_poses" / f"{seq}.txt").reshape(-1, 3, 4)
    P = np.concatenate([P, np.tile([[[0.0, 0.0, 0.0, 1.0]]], (len(P), 1, 1))], 1)
    Tr = None
    for line in (ROOT / "data/semantickitti/sequences" / seq / "calib.txt").read_text().splitlines():
        if line.startswith("Tr:"):
            Tr = np.vstack([np.array([float(v) for v in line.split()[1:]]).reshape(3, 4), [0, 0, 0, 1]])
    return P, Tr


def sph(x: np.ndarray):
    r = np.linalg.norm(x, axis=1)
    az = np.arctan2(x[:, 1], x[:, 0])
    el = np.arctan2(x[:, 2], np.hypot(x[:, 0], x[:, 1]))
    return r, az, el


def candidates(r, az, el, mr, maz, mel):
    """Per current point: (usable, oracle error, first-surface error) against the map points."""
    ka = np.floor((maz + np.pi) / DAZ).astype(np.int64)
    ke = np.floor((mel + np.pi / 2) / DEL).astype(np.int64)
    key = ka * 100000 + ke
    o = np.argsort(key, kind="stable")
    key, mr, maz, mel = key[o], mr[o], maz[o], mel[o]
    na = int(np.ceil(2 * np.pi / DAZ))
    ca = np.floor((az + np.pi) / DAZ).astype(np.int64)
    ce = np.floor((el + np.pi / 2) / DEL).astype(np.int64)
    best = np.full(len(r), np.inf)
    first = np.full(len(r), np.inf)
    nd = np.full(len(r), np.inf)
    ndr = np.full(len(r), np.nan)
    cnt = np.zeros(len(r), dtype=np.int64)
    for da in (-2, -1, 0, 1, 2):
        for de in (-2, -1, 0, 1, 2):
            k = np.mod(ca + da, na) * 100000 + (ce + de)
            lo = np.searchsorted(key, k, "left")
            hi = np.searchsorted(key, k, "right")
            for c in range(CAP):
                j = lo + c
                ok = j < hi
                if not ok.any():
                    break
                jj = np.where(ok, j, 0)
                dphi = np.abs(np.angle(np.exp(1j * (maz[jj] - az))))
                ok &= (dphi < TOL_AZ) & (np.abs(mel[jj] - el) < TOL_EL)
                err = np.where(ok, np.abs(mr[jj] - r), np.inf)
                best = np.minimum(best, err)
                first = np.where(ok & (mr[jj] < first), mr[jj], first)
                ang = np.hypot(dphi * np.cos(el), mel[jj] - el)
                closer = ok & (ang < nd)
                nd = np.where(closer, ang, nd)
                ndr = np.where(closer, mr[jj], ndr)
                cnt += ok
    usable = np.isfinite(best)
    return usable, best, np.where(usable, np.abs(first - r), np.inf), np.where(usable, np.abs(ndr - r), np.inf), cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))
    P, Tr = poses(args.seq)
    iTr = np.linalg.inv(Tr)
    sets = {"prev1": [-1], "prev2": [-2], "prev3": [-3, -2, -1], "prev10": list(range(-10, 0)), "next1": [1], "prev1_next1": [-1, 1],
            "prev3_next1": [-3, -2, -1, 1]}
    sel = [i for i in range(10, len(files) - 1, args.stride)][: args.frames]
    acc: dict = {}
    for i in sel:
        p, laser = read_lattice(str(files[i]))
        r, az, el = sph(p)
        okL1 = np.r_[False, laser[1:] == laser[:-1]]
        dz = np.abs(r - np.r_[r[:1], r[:-1]])
        cls = np.where(~okL1, "first", np.where(dz < 0.02, "smooth", np.where(dz > 0.10, "edge", "mid")))
        far = r > 40.0
        Pi_inv = np.linalg.inv(P[i])
        cache = {}
        for name, offs in sets.items():
            maps = []
            for d in offs:
                j = i + d
                if j not in cache:
                    pj, _ = read_lattice(str(files[j]))
                    T = iTr @ Pi_inv @ P[j] @ Tr
                    cache[j] = pj @ T[:3, :3].T + T[:3, 3]
                maps.append(cache[j])
            m = np.concatenate(maps)
            usable, best, first, near, cnt = candidates(r, az, el, *sph(m))
            l1bad = np.abs(r - np.r_[r[:1], r[:-1]]) >= 0.05
            for cname, cmask in (("all", np.ones(len(r), bool)), ("smooth", cls == "smooth"), ("mid", cls == "mid"),
                                 ("edge", cls == "edge"), ("far", far)):
                a = acc.setdefault(name, {}).setdefault(cname, dict(n=0, usable=0, best5=0, best2=0, first5=0, near5=0,
                                                                     near2=0, near5_L1bad=0, cand=0))
                a["n"] += int(cmask.sum())
                a["usable"] += int((usable & cmask).sum())
                a["best5"] += int(((best < 0.05) & cmask).sum())
                a["best2"] += int(((best < 0.02) & cmask).sum())
                a["first5"] += int(((first < 0.05) & cmask).sum())
                a["near5"] += int(((near < 0.05) & cmask).sum())
                a["near2"] += int(((near < 0.02) & cmask).sum())
                a["near5_L1bad"] += int(((near < 0.05) & l1bad & okL1 & cmask).sum())
                a["cand"] += int(cnt[cmask].sum())
        print(files[i].stem, "done", flush=True)
    out = {}
    for name, d in acc.items():
        out[name] = {c: {k: round(v / max(a["n"], 1), 4) for k, v in a.items() if k != "n"} | {"share": a["n"]}
                     for c, a in d.items()}
    for name in sets:
        print(name, json.dumps({c: {k: v for k, v in o.items() if k != "share"} for c, o in out[name].items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
