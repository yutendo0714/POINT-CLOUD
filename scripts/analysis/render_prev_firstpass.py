"""First pass of HB-143 (2026-12-10): render the previous scan onto this scan's laser cones.

The octree's previous-scan prior (EXP-0178, HB-133) counts the previous scan's voxels near each child: -0.6..-0.7% on
A. But the samples move with the car: the previous rings hit the ground (and walls) at other places than this scan's
rings, so at fine cells the previous voxel rarely is this scan's voxel. Here the previous scan is a surface (each decoded
point with its normal from its decoded neighbours) and this scan's lasers are known cones (side information of the cone
prior): the previous scan's acquisition graph (its range image, from its own cones) is a mesh, and each of its vertical
edges (adjacent lasers, same azimuth, no depth jump) moved by the pose and cut by this scan's cones gives a point where
this scan's laser meets the previous surface - a rendering of the previous scan from this scan's sensor, decodable (the
decoded previous scan, the pose and both scans' cones are on the decoder side). First try (k-NN PCA normals, the
point moved along its plane) was worse than the raw points: on the ground the k nearest neighbours lie on one ring, so
the normal is undetermined.

Measured per frame and posQ, against the raw previous voxels (the 0178 cue):
  * recall / precision: this scan's voxels that hold a cue point (exactly / in the 3^3 neighbourhood) and cue voxels
    that are occupied;
  * distance of this scan's points to the nearest cue point (median, 75th percentile);
  * an entropy proxy at the two finest octree levels: plug-in H(child occupied | context) over the 8 children of every
    occupied node, context = (cone gap bucket, occupied-neighbour bucket of the node) [+ cue in the child, cue count in
    the child's 3^3 cells]. Only relative: the learned model has much more intra context.

  nice -n 19 env OMP_NUM_THREADS=4 python scripts/analysis/render_prev_firstpass.py --seq 08 --n 20
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from pcc.lattice.data import sensor_for
from pcc.lattice.sensor import tproxy, undo_motion
from pcc.models.context.render import render_prev

OFF_MM = 131072.0
REPO = Path(__file__).resolve().parents[2]


def pack(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.int64)
    return (v[:, 0] << 42) | (v[:, 1] << 21) | v[:, 2]


def vox(p: np.ndarray, q: float) -> np.ndarray:
    return np.round((p * 1000.0 + OFF_MM) / q).astype(np.int64)


def render(prev_dec: np.ndarray, sp: dict, T: np.ndarray, m: np.ndarray, a: np.ndarray, c: np.ndarray, **kw):
    """(the rendered points, the raw moved previous points) in this scan's file frame (pcc.models.context.render)."""
    return render_prev(prev_dec, sp["m"], sp["a"], sp["c"], T, m, a, c, **kw), prev_dec @ T[:3, :3].T + T[:3, 3]


def cone_gap(cen: np.ndarray, size: float, m: np.ndarray, a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """|height of the nearest cone above the cell centre| in half-cell units (file-frame centres)."""
    tt = tproxy(np.arctan2(cen[:, 1], cen[:, 0]))
    qs = undo_motion(m, cen, tt)
    ok_c = np.isfinite(a) & np.isfinite(c)
    rho = np.hypot(qs[:, 0], qs[:, 1])
    g = np.abs(qs[:, 2:3] - (a[ok_c][None] * rho[:, None] + c[ok_c][None])).min(1)
    return g / (size / 2)


def nb_count(keys_sorted: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Number of cue cells in the 3^3 neighbourhood of each cell."""
    cnt = np.zeros(len(cells), dtype=np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                kk = pack(cells + np.array([dx, dy, dz]))
                i = np.searchsorted(keys_sorted, kk).clip(max=len(keys_sorted) - 1)
                cnt += keys_sorted[i] == kk
    return cnt


def cond_entropy(y: np.ndarray, ctx: np.ndarray) -> float:
    """Plug-in sum over samples of -log2 p(y | ctx) (bits)."""
    _, inv = np.unique(ctx, return_inverse=True)
    n1 = np.bincount(inv, weights=y.astype(float))
    n = np.bincount(inv).astype(float)
    p1 = n1 / n
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(n1 * np.log2(np.where(p1 > 0, p1, 1)) + (n - n1) * np.log2(np.where(p1 < 1, 1 - p1, 1)))
    return float(h.sum())


def level_stats(V: np.ndarray, cues: dict, q: float, shift: int, m, a, c) -> dict:
    """Children at 2^shift finest voxels (shift 0: the voxels) of the occupied nodes at 2^(shift+1)."""
    ch_occ = np.unique(V >> shift, axis=0)
    par = np.unique(ch_occ >> 1, axis=0)
    off = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    cand = (par[:, None, :] * 2 + off[None]).reshape(-1, 3)
    occ_keys = np.sort(pack(ch_occ))
    y = np.isin(pack(cand), occ_keys)
    size = q * (1 << shift) / 1000.0
    cen = ((cand.astype(float) * (1 << shift)) * q + (q * ((1 << shift) - 1) / 2.0) - OFF_MM) / 1000.0
    gap = cone_gap(cen, size, m, a, c)
    gb = np.digitize(gap, [0.5, 1.0, 1.5, 2.5, 4.0])
    pk = np.sort(pack(par))
    pnb = np.repeat(nb_count(pk, par) - 1, 8)                         # occupied neighbours of the node
    nbb = np.digitize(pnb, [2, 5, 9, 14])
    base = gb * 10 + nbb
    res = dict(n_children=int(len(cand)), n_occ=int(y.sum()), H_base=cond_entropy(y, base))
    feats = {}
    for name, P in cues.items():
        ck = np.sort(np.unique(pack(vox(P, q) >> shift)))
        inside = np.isin(pack(cand), ck)
        nb = np.digitize(nb_count(ck, cand), [1, 2, 4, 7])
        feats[name] = inside.astype(int) * 10 + nb
        res[f"H_{name}"] = cond_entropy(y, base * 100 + feats[name])
        res[f"p_occ_given_in_{name}"] = float(y[inside].mean()) if inside.any() else float("nan")
        res[f"p_occ_given_out_{name}"] = float(y[~inside].mean())
        res[f"frac_in_{name}"] = float(inside.mean())
    if len(feats) == 2:
        f1, f2 = feats.values()
        res["H_both"] = cond_entropy(y, (base * 100 + f1) * 100 + f2)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--posq", default="64,32,16")
    ap.add_argument("--out", default=str(REPO / "outputs" / "analysis" / "render_prev_firstpass.json"))
    args = ap.parse_args()
    root = REPO / "data" / "semantickitti" / "sequences" / args.seq / "velodyne"
    files = sorted(root.glob("*.bin"))[args.stride // 2::args.stride][: args.n]   # not the first scans (08/000001's pose is off)
    posqs = [float(v) for v in args.posq.split(",")]
    rows = []
    for f in files:
        s = sensor_for(str(f), with_prev=True)
        if s is None or not s["valid"] or s.get("prev") is None:
            continue
        sp = sensor_for(str(f.with_name(f"{int(f.stem) - 1:06d}.bin")))
        if sp is None or not sp["valid"]:
            continue
        cur = np.fromfile(f, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        for q in posqs:
            vp = np.unique(vox(s["prev"], q), axis=0)
            prev_dec = (vp * q - OFF_MM) / 1000.0                       # the decoded previous scan
            ren, raw = render(prev_dec, sp, s["T"], s["m"], s["a"], s["c"])
            V = np.unique(vox(cur, q), axis=0)
            cen = (V * q - OFF_MM) / 1000.0
            row = dict(frame=f.stem, posq=q, n_vox=int(len(V)), n_raw=int(len(raw)), n_ren=int(len(ren)))
            for name, P in (("raw", raw), ("ren", ren)):
                ck = np.sort(np.unique(pack(vox(P, q))))
                hit = np.isin(pack(V), ck)
                row[f"recall_{name}"] = float(hit.mean())
                row[f"recall27_{name}"] = float((nb_count(ck, V) > 0).mean())
                row[f"precision_{name}"] = float(np.isin(ck, pack(V)).mean())
                d, _ = cKDTree(P).query(cen, k=1, workers=4)
                row[f"d50_{name}_mm"] = float(np.median(d) * 1000)
                row[f"d75_{name}_mm"] = float(np.percentile(d, 75) * 1000)
            for shift in (0, 1):
                st = level_stats(V, {"raw": raw, "ren": ren}, q, shift, s["m"], s["a"], s["c"])
                row.update({f"L{shift}_{k}": v for k, v in st.items()})
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))
    for q in posqs:
        R = [r for r in rows if r["posq"] == q]
        if not R:
            continue
        npts = sum(r["n_vox"] for r in R)
        msg = [f"posQ {q:g}: {len(R)} frames"]
        for name in ("raw", "ren"):
            msg.append(f"{name}: recall {np.mean([r[f'recall_{name}'] for r in R]):.3f} "
                       f"(27: {np.mean([r[f'recall27_{name}'] for r in R]):.3f}) precision "
                       f"{np.mean([r[f'precision_{name}'] for r in R]):.3f} d50 "
                       f"{np.mean([r[f'd50_{name}_mm'] for r in R]):.1f} mm d75 {np.mean([r[f'd75_{name}_mm'] for r in R]):.1f} mm")
        for shift in (0, 1):
            hb = sum(r[f"L{shift}_H_base"] for r in R)
            parts = [f"L{shift}: base {hb / npts:.3f} bit/voxel"]
            for name in ("raw", "ren", "both"):
                h = sum(r[f"L{shift}_H_{name}"] for r in R)
                parts.append(f"{name} {h / npts:.3f} ({(h - hb) / hb * 100:+.1f}%)")
            msg.append(", ".join(parts))
        print("\n  ".join(msg))


if __name__ == "__main__":
    main()
