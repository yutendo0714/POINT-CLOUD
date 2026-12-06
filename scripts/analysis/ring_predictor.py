"""G13-0 (HB-81, ADR-0011): does the scan line (LiDAR ring) tell where the point lies inside a fine-level node?

KITTI stores the points of each laser together, in azimuth order; a new laser starts where the azimuth wraps from
+pi to -pi, so every point gets its ring id from the point order (the decoder would have to infer the ring from the
decoded coarse geometry - the rings are 7 mrad apart, the fine nodes < 2 mrad - this diagnostic uses the order).

For every node of a fine level b with exactly one occupied child, the other nodes of the same ring are ordered by
azimuth and the K nearest on each side (the node itself excluded) are fitted with a line in azimuth, per
coordinate. The fit's value at the node's azimuth is where the ring is expected to pass through the node: its
offset from the node centre, in node units (-0.5..0.5 inside the node), is the feature f = (fx, fy, fz). Every
input is decoded information at level b (node centres of the same level), so a codec could compute f before
coding the node's children. Label: the child octant (bit 0 = x, 1 = y, 2 = z, as ELiC's LocalFeatureNet).

Outputs per level: share of single-child nodes, per-axis accuracy of sign(f) as the child bit, and the cross-entropy
of the child octant given binned f (a table fitted on half of the frames, evaluated on the other half) next to the
marginal entropy of the octant. Compare with the codec's actual bits per node (--model-bits, from model_level_bits.py).

  python scripts/analysis/ring_predictor.py --frames 40 --stride 100 --out outputs/runs/ANA-0008/ring_pred.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SENSOR_OFFSET_MM = 131072


def rings_from_order(p: np.ndarray) -> np.ndarray:
    az = np.arctan2(p[:, 1], p[:, 0])
    jumps = np.where(np.diff(az) < -np.pi)[0]
    starts = np.r_[0, jumps + 1]
    return np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(p)]))


def level_nodes(q: np.ndarray, ring: np.ndarray, B: int, b: int):
    """Nodes of level b: centres (finest units), occupancy (8 bit), ring of the first point, #points."""
    s = B - b
    node = q >> s
    key = (node[:, 0] << 42) | (node[:, 1] << 21) | node[:, 2]
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    first = np.r_[0, np.where(np.diff(key_s) != 0)[0] + 1]
    child = (q[order] >> (s - 1)) & 1
    octant = child[:, 0] | (child[:, 1] << 1) | (child[:, 2] << 2)
    occ = np.bitwise_or.reduceat((1 << octant).astype(np.int64), first)
    nodes = node[order][first]
    centre = (nodes.astype(np.float64) + 0.5) * (1 << s)
    # mean centre of the occupied children (what a node "says" once its children are decoded)
    ch = (q[order] >> (s - 1)).astype(np.float64)
    ukey = (q[order] >> (s - 1))
    ck = (ukey[:, 0] << 42) | (ukey[:, 1] << 21) | ukey[:, 2]
    new_child = np.r_[True, (np.diff(ck) != 0)] | np.isin(np.arange(len(ck)), first)
    w = new_child.astype(np.float64)              # one vote per occupied child
    csum = np.add.reduceat(ch * w[:, None], first)
    cnt = np.add.reduceat(w, first)
    child_centre = (csum / cnt[:, None] + 0.5) * (1 << (s - 1))
    return centre, occ, ring[order][first], np.diff(np.r_[first, len(q)]), child_centre


def ring_fit(centre: np.ndarray, rid: np.ndarray, origin: float, size: float, K: int, max_gap: float,
             nb_pos: np.ndarray | None = None, src: np.ndarray | None = None):
    """Offset of the ring's local line fit from each node centre, in node units; NaN if < 2 neighbours.

    nb_pos: positions the neighbours contribute (default: their centres; e.g. their decoded children's centre);
    src: neighbours allowed (default: all nodes; e.g. group A only, for group B's prediction after group A).
    """
    nb_pos = centre if nb_pos is None else nb_pos
    src = np.ones(len(centre), dtype=bool) if src is None else src
    v = centre - origin
    az = np.arctan2(v[:, 1], v[:, 0])
    n = len(centre)
    f = np.full((n, 3), np.nan)
    resid = np.full(n, np.nan)
    nnb = np.zeros(n, dtype=np.int64)
    order = np.lexsort((az, rid))
    rs, azs = rid[order], az[order]
    starts = np.r_[0, np.where(np.diff(rs) != 0)[0] + 1, n]
    for a, e in zip(starts[:-1], starts[1:]):
        m = e - a
        if m < 3:
            continue
        idx_all = order[a:e]
        # neighbours: the K nearest allowed nodes (src) on each side along the ring
        sidx = idx_all[src[idx_all]]
        A_s = azs[a:e][src[idx_all]]
        if len(sidx) < 2:
            continue
        idx = idx_all
        A = azs[a:e]
        C = centre[idx]
        pos = np.searchsorted(A_s, A)                      # first allowed neighbour at or after each node
        offs = np.r_[np.arange(-K, 0), np.arange(0, K)]
        j = pos[:, None] + offs[None, :]
        valid = (j >= 0) & (j < len(sidx))
        jc = np.clip(j, 0, len(sidx) - 1)
        valid &= sidx[jc] != idx[:, None]                  # never the node itself
        P = nb_pos[sidx]
        dA = A_s[jc] - A[:, None]
        # neighbours too far along the ring (gaps, other side of an occluder) are dropped
        ok = valid & (np.abs(dA) * np.linalg.norm(C - origin, axis=1)[:, None] < max_gap * size)
        w = ok.astype(np.float64)
        sw = w.sum(1)
        good = sw >= 2
        mx = (w * dA).sum(1) / np.maximum(sw, 1)
        vx = (w * (dA - mx[:, None]) ** 2).sum(1)
        for d in range(3):
            Y = P[jc, d]
            my = (w * Y).sum(1) / np.maximum(sw, 1)
            cov = (w * (dA - mx[:, None]) * (Y - my[:, None])).sum(1)
            slope = np.where(vx > 1e-18, cov / np.maximum(vx, 1e-18), 0.0)
            pred = my - slope * mx            # value at dA = 0 (the node's own azimuth)
            f[idx[good], d] = (pred[good] - C[good, d]) / size
            if d == 2:
                r = Y - (my[:, None] + slope[:, None] * (dA - mx[:, None]))
                resid[idx[good]] = np.sqrt((w * r ** 2).sum(1)[good] / sw[good]) / size
        nnb[idx] = sw.astype(np.int64)
    return f, resid, nnb


def table_xent(F: np.ndarray, y: np.ndarray, train: np.ndarray, bins: np.ndarray, alpha: float = 0.5) -> float:
    """Cross-entropy (bits) on ~train of the octant given the binned offsets, table fitted on train."""
    nb = len(bins) + 1
    cell = np.zeros(len(y), dtype=np.int64)
    for d in range(F.shape[1]):
        cell = cell * nb + np.digitize(F[:, d], bins)
    cnt = np.zeros((nb ** F.shape[1], 8))
    np.add.at(cnt, (cell[train], y[train]), 1.0)
    p = (cnt + alpha) / (cnt.sum(1, keepdims=True) + 8 * alpha)
    te = ~train
    return float(-np.log2(p[cell[te], y[te]]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--levels", type=int, nargs="+", default=[11, 12, 13, 14, 15])
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--max-gap", type=float, default=8.0, help="max arc length to a neighbour, in node sizes")
    ap.add_argument("--split", action="store_true",
                    help="group A / B alternate along each ring; group B is fitted on group A's decoded children")
    ap.add_argument("--out", default="outputs/runs/ANA-0008/ring_pred.npz")
    args = ap.parse_args()

    files = sorted((ROOT / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))[::args.stride]
    files = files[:args.frames]
    rec = {k: [] for k in ("frame", "level", "f", "resid", "nnb", "octant", "single", "rng", "npts")}
    origin = SENSOR_OFFSET_MM / args.posq
    for fi, path in enumerate(files):
        p = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        ring = rings_from_order(p)
        q = np.round((p * 1000.0 + SENSOR_OFFSET_MM) / args.posq).astype(np.int64)
        B = int(np.ceil(np.log2(q.max() + 1)))
        for b in args.levels:
            centre, occ, rid, npts, child_centre = level_nodes(q, ring, B, b)
            size = float(1 << (B - b))
            if args.split:
                v = centre - origin
                az = np.arctan2(v[:, 1], v[:, 0])
                o = np.lexsort((az, rid))
                rank = np.empty(len(o), dtype=np.int64)
                rs = rid[o]
                start = np.r_[0, np.where(np.diff(rs) != 0)[0] + 1]
                first_of = np.repeat(start, np.diff(np.r_[start, len(o)]))
                rank[o] = np.arange(len(o)) - first_of
                grp_a = rank % 2 == 0
                f, resid, nnb = ring_fit(centre, rid, origin, size, args.K, args.max_gap,
                                         nb_pos=child_centre, src=grp_a)
                f[grp_a] = np.nan                         # evaluate group B only
            else:
                f, resid, nnb = ring_fit(centre, rid, origin, size, args.K, args.max_gap)
            single = (occ & (occ - 1)) == 0
            octant = np.where(single, np.log2(np.maximum(occ, 1)).astype(np.int64), -1)
            rec["frame"].append(np.full(len(occ), fi)); rec["level"].append(np.full(len(occ), b))
            rec["f"].append(f); rec["resid"].append(resid); rec["nnb"].append(nnb)
            rec["octant"].append(octant); rec["single"].append(single); rec["npts"].append(npts)
            rec["rng"].append(np.linalg.norm(centre - origin, axis=1) * args.posq / 1000.0)
        if fi % 10 == 0:
            print(f"[ring] frame {fi + 1}/{len(files)} {path.name}: {len(p)} points, B={B}", flush=True)
    R = {k: np.concatenate(v) for k, v in rec.items()}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **R, files=np.array([str(f) for f in files]), args=json.dumps(vars(args)))

    train = (R["frame"] % 2) == 0
    bins = np.array([-0.5, -0.3, -0.15, -0.05, 0.0, 0.05, 0.15, 0.3, 0.5])
    print("\n| level | nodes | single-child | with fit | acc x | acc y | acc z | acc z, abs(fz)>0.25 (share) | H(octant) | H(octant given f) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    summary = {}
    for b in args.levels:
        m = R["level"] == b
        s = m & R["single"]
        g = s & np.isfinite(R["f"][:, 0])
        oc = R["octant"][g]
        F = R["f"][g]
        bit = np.stack([(oc >> d) & 1 for d in range(3)], 1)
        acc = [(np.sign(F[:, d]) > 0).astype(int) == bit[:, d] for d in range(3)]
        strong = np.abs(F[:, 2]) > 0.25
        tr = train[g]
        pm = np.bincount(oc[tr], minlength=8) + 0.5
        pm = pm / pm.sum()
        h0 = float(-np.log2(pm[oc[~tr]]).mean())
        h1 = table_xent(np.clip(F, -0.75, 0.75), oc, tr, bins)
        summary[b] = dict(nodes=int(m.sum()), single=int(s.sum()), fit=int(g.sum()), acc=[float(a.mean()) for a in acc],
                          acc_z_strong=float(acc[2][strong].mean()) if strong.any() else float("nan"),
                          strong_share=float(strong.mean()), H0=h0, H1=h1)
        print(f"| b{b} | {m.sum()} | {s.sum() / max(m.sum(), 1):.1%} | {g.sum() / max(s.sum(), 1):.1%} | "
              f"{acc[0].mean():.3f} | {acc[1].mean():.3f} | {acc[2].mean():.3f} | "
              f"{summary[b]['acc_z_strong']:.3f} ({strong.mean():.1%}) | {h0:.3f} | {h1:.3f} |")
    (out.parent / "ring_pred_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
