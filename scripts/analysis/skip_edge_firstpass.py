"""HB-185 first pass (2026-12-19): would a skip edge across an occluder carry range information the windows miss?

The step points (range change > 10% from the laser's previous return: 5% of the points, 11-15% of the bits, ~10.7 bits
of range at posQ 4) are where the coder is least sure which surface comes next. Behind a narrow occluder (a pole, a
car, a person) the background reappears, and its range was seen by the same laser just before the occluder - possibly
more than the 8 previous returns (prev 8) back. This counts, per point kind, whether the point's range is matched
(within max(3 cm, 1%)) by: the laser's previous 8 returns (the chain window); the rows above (row 1 offsets -6..+5,
row 2 -4..+3, row 3 -2..+1 around the nearest return in azimuth, as the model's windows); the laser's returns 9-64
back; and, as a decodable skip edge, the last return before the most recent > 10% jump that is still within 64
returns (the far side of the occluder). True positions (the decoded ones differ by less than a voxel). No model.

  python scripts/analysis/skip_edge_firstpass.py --stride 400
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.data import LatticeFrames  # noqa: E402

ROWS = ((1, range(-6, 6)), (2, range(-4, 4)), (3, range(-2, 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--seqs", default="08")
    ap.add_argument("--far", type=int, default=64)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ground", action="store_true",
                    help="HB-186: also whether the point lies on the frame's ground plane (RANSAC on the true points, "
                         "an upper bound of a ground hypothesis: the ray's crossing with one plane per frame)")
    ap.add_argument("--ground-h", type=float, default=0.0, help="on the ground = within this height of the plane (m)")
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", a.seqs.split(","), a.stride)]
    ds = LatticeFrames(files)
    acc = {k: [] for k in ("kind", "h8", "hrow", "hfar", "hskip", "r", "gnd")}
    rs = np.random.default_rng(0)
    for i in range(len(ds)):
        b = ds[i]
        p = b["p"].numpy() if hasattr(b["p"], "numpy") else np.asarray(b["p"])
        laser = np.asarray(b["laser"])
        u = np.asarray(b["u"], dtype=np.float64)
        n = len(p)
        r = np.linalg.norm(p, axis=1)
        prev_same = np.r_[False, laser[1:] == laser[:-1]]
        rel = np.full(n, np.inf)
        rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
        kind = np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2)))
        tol = np.maximum(0.03, 0.01 * r)
        ar = np.arange(n)

        def hit_back(lo, hi):
            h = np.zeros(n, bool)
            for j in range(lo, hi + 1):
                idx = ar - j
                ok = idx >= 0
                idc = np.clip(idx, 0, n - 1)
                ok &= laser[idc] == laser
                h |= ok & (np.abs(r[idc] - r) <= tol)
            return h
        h8 = hit_back(1, 8)
        hfar = hit_back(9, a.far)
        # rows above: around the nearest return of laser - o in the data's azimuth units (all of the row is decoded
        # before the target in the wavefront within the window's reach; the model uses the decoded azimuths)
        hrow = np.zeros(n, bool)
        for l_ in np.unique(laser):
            s = np.where(laser == l_)[0]
            for o, offs in ROWS:
                sa = np.where(laser == l_ - o)[0]
                if len(sa) == 0:
                    continue
                pos = np.clip(np.searchsorted(u[sa], u[s]), 0, len(sa) - 1)
                for k in offs:
                    jj = sa[np.clip(pos + k, 0, len(sa) - 1)]
                    hrow[s] |= np.abs(r[jj] - r[s]) <= tol[s]
        # the skip edge: the last return before the most recent > 10% jump of the laser (within `far` returns), i.e.
        # the far side of the segment the laser is on now (decodable: jumps are seen in the decoded ranges)
        jump = np.r_[False, prev_same[1:] & (rel[1:] >= 0.10)]
        hskip = np.zeros(n, bool)
        last_jump = -1
        for t in range(n):                       # the jump at or before t-1 (the target's own jump is not decoded)
            if not prev_same[t]:
                last_jump = -1
                continue
            if last_jump > 0 and t - last_jump <= a.far:
                j0 = last_jump - 1               # the return before that jump
                if laser[j0] == laser[t] and abs(r[j0] - r[t]) <= tol[t]:
                    hskip[t] = True
            if jump[t]:
                last_jump = t
        gnd = np.zeros(n, bool)
        if a.ground:
            # RANSAC plane on the low points (z < -1.2 m, range < 40 m), refined by least squares on its inliers;
            # a point is on the ground if its ray's crossing with the plane is within tol of its range
            cand = np.where((p[:, 2] < -1.2) & (r < 40.0))[0]
            best, bn = None, -1
            for _ in range(200):
                tri = p[rs.choice(cand, 3, replace=False)]
                nv = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                if np.linalg.norm(nv) < 1e-9:
                    continue
                nv /= np.linalg.norm(nv)
                if abs(nv[2]) < 0.9:
                    continue
                dd = -nv @ tri[0]
                inl = np.abs(p[cand] @ nv + dd) < 0.05
                if inl.sum() > bn:
                    best, bn = (nv, dd), inl.sum()
            nv, dd = best
            inl = cand[np.abs(p[cand] @ nv + dd) < 0.05]
            A = np.c_[p[inl, 0], p[inl, 1], np.ones(len(inl))]
            cz, *_ = np.linalg.lstsq(A, p[inl, 2], rcond=None)        # z = c0 x + c1 y + c2
            nv = np.array([cz[0], cz[1], -1.0]); dd = cz[2]
            nn = np.linalg.norm(nv); nv, dd = nv / nn, dd / nn
            dirs = p / r[:, None]
            den = dirs @ nv
            t_ = np.where(np.abs(den) > 1e-6, -dd / np.where(np.abs(den) > 1e-6, den, 1.0), np.inf)
            gnd = (t_ > 0) & (np.abs(t_ - r) <= tol)
            if a.ground_h:                  # looser: within ground_h (m) of the plane, whatever the angle
                gnd = np.abs(p @ nv + dd) <= a.ground_h
        for k, v in (("kind", kind), ("h8", h8), ("hrow", hrow), ("hfar", hfar), ("hskip", hskip), ("r", r),
                     ("gnd", gnd)):
            acc[k].append(v)
        print(i, n, flush=True)
    c = {k: np.concatenate(v) for k, v in acc.items()}
    out = {}
    for kk, name in enumerate(["smooth", "slope", "step"]):
        m = c["kind"] == kk
        win = c["h8"] | c["hrow"]
        row = dict(points=float(m.mean()), chain8=float(c["h8"][m].mean()), rows=float(c["hrow"][m].mean()),
                   windows=float(win[m].mean()), far_only=float((c["hfar"] & ~win)[m].mean()),
                   skip_only=float((c["hskip"] & ~win)[m].mean()), skip=float(c["hskip"][m].mean()))
        if a.ground:
            row["ground"] = float(c["gnd"][m].mean())
            row["ground_unmatched"] = float((c["gnd"] & ~win)[m].mean())
            row["unmatched"] = float((~win)[m].mean())
            print(f"        on the ground plane {row['ground']:6.1%}; unmatched by the windows {row['unmatched']:6.1%}, of which "
                  f"on the ground plane {row['ground_unmatched']:6.1%} of the kind")
        out[name] = row
        print(f"{name:6s} {m.mean():6.1%} of points: matched by chain 8 {row['chain8']:6.1%}, rows above {row['rows']:6.1%}, "
              f"either {row['windows']:6.1%} | only 9-{a.far} back {row['far_only']:6.1%} | skip edge {row['skip']:6.1%} "
              f"(only the skip edge {row['skip_only']:6.1%})")
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
