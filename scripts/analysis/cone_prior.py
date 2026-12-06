"""ANA-0010 (2): how much of the octree's fine-level information do the laser cones fix? (decodable prior)

Side information: KITTI's motion compensation (5 parameters) and the 64 laser cones z = a_k rho + c_k (sensor frame)
of the scan (pcc.lattice.sensor.fit_sensor). For every occupied node of level b (posQ grid, finest = voxels), the
decoder knows the node's box. It finds the cones that cross the box (sensor frame, motion undone at the node's
azimuth; elevation interval of the 8 corners against each laser's cone) and, if exactly one crosses, the height at
which that cone passes the node's centre column -> f = (z_cone - z_min) / size in [0, 1].
Points of that laser lie on its cone to ~0.03 mrad, so f predicts the z half of the children.

Reported per level: share of nodes crossed by 0 / 1 / >1 cones, z-bit accuracy of "f < 0.5" for single-cone
nodes whose children are all in one z half, and the empirical entropy of the 8-bit child occupancy (a) marginal,
(b) given the binned f (8 bins) and the cone count -- a lower-bound style estimate of what a context model could
take from the cone; next to the codec's (EXP-0123) bits per node of that level if given.

  python scripts/analysis/cone_prior.py --frames 10 --stride 400 --posq 4 --out outputs/runs/ANA-0010/cone_prior_q4.json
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
from pcc.lattice.sensor import fit_sensor, read_lattice, tproxy, undo_motion  # noqa: E402
from ray_model import ent  # noqa: E402

OFF_MM = 131072.0
CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.float64)


def level_nodes(vox: np.ndarray, s: int):
    """Occupied nodes at shift s (node = vox >> s): integer coords and the 8-bit child occupancy."""
    node = vox >> s
    child = (vox >> (s - 1)) & 1
    oct_ = child[:, 0] * 4 + child[:, 1] * 2 + child[:, 2]          # bit 0 = z
    key = (node[:, 0] << 42) | (node[:, 1] << 21) | node[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    occ = np.zeros(len(uk), dtype=np.int64)
    np.bitwise_or.at(occ, inv, (1 << oct_).astype(np.int64))
    first = np.zeros(len(uk), dtype=np.int64)
    first[inv[::-1]] = np.arange(len(inv))[::-1]
    return node[first], occ


def frame_stats(path, posq, levels, B):
    p, laser = read_lattice(path)
    m, a, c = fit_sensor(p, laser, sub=24)
    vox = np.round((p * 1000 + OFF_MM) / posq).astype(np.int64)
    out = {}
    for b in levels:
        s = B - b
        nodes, occ = level_nodes(vox, s)
        size = (1 << s) * posq / 1000.0                                  # metres
        lo = (nodes.astype(np.float64) * (1 << s) * posq - posq / 2 - OFF_MM) / 1000.0   # box min corner (m)
        cen = lo + size / 2
        t = tproxy(np.arctan2(cen[:, 1], cen[:, 0]))
        # corners in the sensor frame (motion at the node centre's time)
        qc = np.stack([undo_motion(m, lo + CORNERS[i] * size, t) for i in range(8)], 1)    # (n, 8, 3)
        rho = np.hypot(qc[..., 0], qc[..., 1])
        # signed vertical offset of each corner from each cone: z - a_k rho - c_k ; the cone crosses the box if the
        # sign changes among the corners (cones are near-planar over a box)
        n = len(nodes)
        cnt = np.zeros(n, dtype=np.int64)
        which = np.full(n, -1)
        for k in range(len(a)):
            g = qc[..., 2] - a[k] * rho - c[k]
            cross = (g.min(1) <= 0) & (g.max(1) >= 0)
            cnt += cross
            which = np.where(cross & (which < 0), k, which)
        # height of the single cone at the box's centre column, in box units
        qcen = undo_motion(m, cen, t)
        rc = np.hypot(qcen[:, 0], qcen[:, 1])
        k1 = np.maximum(which, 0)
        zc = a[k1] * rc + c[k1]
        zmin_s = qcen[:, 2] - size / 2                                      # box z range around the centre (sensor frame)
        f = np.clip((zc - zmin_s) / size, -0.01, 1.01)
        single = cnt == 1
        lower = (occ & 0b01010101) != 0                                     # children with z bit 0
        upper = (occ & 0b10101010) != 0
        onez = single & (lower ^ upper)
        acc = float(((f[onez] >= 0.5) == upper[onez]).mean()) if onez.any() else float("nan")
        fb = np.where(single, np.clip((f * 8).astype(int), 0, 7), -1 - np.minimum(cnt, 2))
        out[b] = dict(nodes=int(n), pts=int(len(p)), cones0=float((cnt == 0).mean()), cones1=float(single.mean()),
                      cones2=float((cnt >= 2).mean()), zacc_single=acc, onez_share=float(onez.mean()),
                      H_marg=ent(occ), H_cone=ent(occ, fb))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--levels", type=int, nargs="+", default=None)
    ap.add_argument("--model-bits", default="outputs/runs/ANA-0009/level_bits_EXP-0123.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    B = {4.0: 16, 16.0: 14, 64.0: 12}.get(args.posq, 16)
    levels = args.levels or list(range(B - 5, B))
    files = sorted((ROOT / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))[::args.stride][: args.frames]
    acc = {}
    for f in files:
        r = frame_stats(str(f), args.posq, levels, B)
        for b, v in r.items():
            acc.setdefault(b, []).append(v)
        print(f.stem, " ".join(f"b{b}: 1cone {v['cones1']:.2f} zacc {v['zacc_single']:.3f} H {v['H_marg']:.2f}->{v['H_cone']:.2f}"
                               for b, v in r.items()), flush=True)
    mb = {}
    mp = ROOT / args.model_bits
    if mp.exists():
        j = json.loads(mp.read_text())["posq"].get(f"{args.posq:g}")
        if j:
            mb = {int(k): v for k, v in j["per_level_bpp"].items()}
    summ = {}
    for b, vs in acc.items():
        nodes = sum(v["nodes"] for v in vs)
        pts = sum(v["pts"] for v in vs)
        w = np.array([v["nodes"] for v in vs], dtype=np.float64)
        d = {k: float(np.average([v[k] for v in vs], weights=w)) for k in ["cones0", "cones1", "cones2", "zacc_single", "onez_share", "H_marg", "H_cone"]}
        d["nodes_per_point"] = nodes / pts
        d["H_cone_bpp"] = d["H_cone"] * nodes / pts
        d["H_marg_bpp"] = d["H_marg"] * nodes / pts
        # the codec's level b codes the children of the nodes of level b (same numbering: b15 = 8 mm nodes at posQ 4)
        if b in mb:
            d["model_bpp_children"] = mb[b]
        summ[b] = d
        print(f"level b{b}: nodes/pt {d['nodes_per_point']:.3f}; cones 0/1/>1 {d['cones0']:.2f}/{d['cones1']:.2f}/{d['cones2']:.2f}; "
              f"z-bit acc (single cone, one z half) {d['zacc_single']:.4f} on {d['onez_share']:.2f} of nodes; "
              f"H(child) {d['H_marg']:.3f} -> H(child | cone) {d['H_cone']:.3f} bits/node = {d['H_marg_bpp']:.2f} -> {d['H_cone_bpp']:.2f} bpp"
              + (f"; codec {d['model_bpp_children']:.2f} bpp" if "model_bpp_children" in d else ""), flush=True)
    if args.out:
        o = ROOT / args.out
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(dict(posq=args.posq, summary=summ), indent=1))


if __name__ == "__main__":
    main()
