"""L11 / G13 first pass (proposal 2026-12-07, HB-104): free space along the rays. A return at range r means the ray
from the sensor to it crossed empty space. When the octree codes the children of level b, every node of level b is
known, and so is each node's ray (laser from the cone, azimuth from the node centre; or the firing lattice inferred
by the decoder, EXP-0155). A ray that reaches a node *further away* crosses the nearer nodes it passes through: the
children of those nearer nodes that the ray passes through are free (within the beam's width). Decodable: rays of
level-b nodes only.

Measured (posQ 4, levels b12 .. b15, single-point nodes; the child occupancy symbol of each node):
  share of nodes crossed by at least one other node's ray (towards a farther node), the number of children marked
  free, how often the true child is among them (a hard constraint would then be wrong), and
  H(child | cone bin) vs H(child | cone bin, free-children mask) (empirical, as ray_locked_octree.py).
Rays: from the sensor origin of the node's laser cone (apex (0, 0, c_k), motion undone) towards the centre of the far
node (no firing lattice); a ray is narrowed to the line through the far node's centre.

  source env/activate.sh
  python scripts/analysis/l11_visibility.py --frames 5 --stride 800 --posq 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.lattice.sensor import read_lattice, redo_motion, tproxy, undo_motion  # noqa: E402
from ray_model import ent  # noqa: E402

OFF_MM = 131072.0
CACHE = ROOT / "outputs" / "cache" / "kitti_sensor"


def frame(path, fi, posq, B, levels, sens, samples):
    p, _ = read_lattice(path)
    m, a, c = sens["m"][fi], sens["a"][fi], sens["c"][fi]
    K = int(np.isfinite(a).sum())
    a, c = np.nan_to_num(a[:K]), np.nan_to_num(c[:K])
    vox = np.unique(np.round((p * 1000 + OFF_MM) / posq).astype(np.int64), axis=0)
    out = {}
    for b in levels:
        sh = B - b
        node = vox >> sh
        key = (node[:, 0] << 42) | (node[:, 1] << 21) | node[:, 2]
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        nodes = np.stack([(uk >> 42) & ((1 << 21) - 1), (uk >> 21) & ((1 << 21) - 1), uk & ((1 << 21) - 1)], 1)
        n = len(uk)
        child = (vox >> (sh - 1)) & 1
        occ = np.zeros(n, dtype=np.int64)
        np.bitwise_or.at(occ, inv, (1 << (child[:, 0] * 4 + child[:, 1] * 2 + child[:, 2])).astype(np.int64))
        size = (1 << sh) * posq / 1000.0
        lo = (nodes.astype(np.float64) * (1 << sh) * posq - posq / 2 - OFF_MM) / 1000.0
        cen = lo + size / 2
        t = tproxy(np.arctan2(cen[:, 1], cen[:, 0]))
        qs = undo_motion(m, cen, t)
        rho = np.hypot(qs[:, 0], qs[:, 1])
        k = np.abs(qs[:, 2:3] - (a[None] * rho[:, None] + c[None])).argmin(1)
        apex = redo_motion(m, np.c_[np.zeros(n), np.zeros(n), c[k]], t)       # the laser's apex in the file frame
        dist = np.linalg.norm(cen - apex, axis=1)
        dirs = (cen - apex) / dist[:, None]
        # sample every ray between its apex and its node (excluding the last node width): which nodes it crosses
        free = np.zeros(n, dtype=np.int64)
        hit_nodes = np.zeros(n, dtype=bool)
        srt = np.argsort(uk)
        uks = uk[srt]
        for f in np.linspace(0.0, 1.0, samples, endpoint=False)[1:]:
            x = apex + (f * (dist - 1.5 * size))[:, None] * dirs
            vq = np.floor(((x * 1000 + OFF_MM) / posq + 0.5)).astype(np.int64)  # voxel coords of the sample
            nq = vq >> sh
            kk = (nq[:, 0] << 42) | (nq[:, 1] << 21) | nq[:, 2]
            j = np.clip(np.searchsorted(uks, kk), 0, n - 1)
            hit = (uks[j] == kk) & (f * (dist - 1.5 * size) > 0.3)
            if not hit.any():
                continue
            tgt = srt[j[hit]]
            cq = (vq[hit] >> (sh - 1)) & 1
            free_bits = (1 << (cq[:, 0] * 4 + cq[:, 1] * 2 + cq[:, 2])).astype(np.int64)
            np.bitwise_or.at(free, tgt, free_bits)
            hit_nodes[tgt] = True
        single = cnt == 1
        sel = single
        true_free = (occ & free) != 0
        lo_c = np.clip((((a[k] * rho + c[k]) - (qs[:, 2] - size / 2)) / size * 8).astype(int), -1, 8)
        out[b] = dict(n=int(sel.sum()), crossed=float(hit_nodes[sel].mean()),
                      free_children=float(np.mean([bin(v).count("1") for v in free[sel & hit_nodes][:20000]]))
                      if (sel & hit_nodes).any() else 0.0,
                      true_marked_free=float(true_free[sel & hit_nodes].mean()) if (sel & hit_nodes).any() else 0.0,
                      H_cone=ent(occ[sel], lo_c[sel]), H_cone_free=ent(occ[sel], np.c_[lo_c[sel], free[sel]]),
                      H_cone_crossed_only=ent(occ[sel & hit_nodes], lo_c[sel & hit_nodes]) if (sel & hit_nodes).any() else 0.0,
                      H_cone_free_crossed_only=ent(occ[sel & hit_nodes], np.c_[lo_c[sel & hit_nodes], free[sel & hit_nodes]])
                      if (sel & hit_nodes).any() else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--stride", type=int, default=800)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    B = {4.0: 16, 16.0: 14, 64.0: 12}[args.posq]
    levels = [bb for bb in (12, 13, 14, 15) if bb < B]
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
    sel = list(range(0, len(files), args.stride))[: args.frames]
    z = np.load(CACHE / "08.npz")
    sens = dict(m=z["m"], a=z["a"], c=z["c"])
    acc = {}
    for fi in sel:
        for b, v in frame(str(files[fi]), fi, args.posq, B, levels, sens, args.samples).items():
            acc.setdefault(b, []).append(v)
        print(files[fi].stem, {b: round(acc[b][-1]["H_cone"] - acc[b][-1]["H_cone_free"], 4) for b in levels}, flush=True)
    summ = {}
    for b, vs in acc.items():
        w = np.array([v["n"] for v in vs], dtype=np.float64)
        summ[b] = {kk: float(np.average([v[kk] for v in vs], weights=w)) for kk in vs[0] if kk != "n"}
        d = summ[b]
        print(f"b{b}: crossed by a farther node's ray {d['crossed']:.3f}, free children {d['free_children']:.2f}, "
              f"true child marked free {d['true_marked_free']:.3f}; H | cone {d['H_cone']:.3f} -> | cone + free "
              f"{d['H_cone_free']:.3f} (crossed nodes only: {d['H_cone_crossed_only']:.3f} -> "
              f"{d['H_cone_free_crossed_only']:.3f})", flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
