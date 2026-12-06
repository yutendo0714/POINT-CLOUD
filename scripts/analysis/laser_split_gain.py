"""ANA-0010 (3): coding the octree's fine levels in an order defined by the acquisition graph - what does a node gain
when the rings above and below it are already decoded at the next resolution?

Split of level b (single-cone nodes): group A = nodes whose (decoder-known) nearest laser cone has an even index,
group B = odd. A is coded first, so when B is coded, the children of every A node are known. For a B node on laser
k, the A nodes on lasers k - 1 and k + 1 nearest in azimuth give (through their decoded children's centres) the range
at which the surface crosses the neighbouring rings; their mean, put on the B node's cone at the node's azimuth,
predicts where in the node the point is -> the predicted child octant.

Reported per level, for group B nodes with one occupied child: H(child) | cone bin (the cone prior alone, as
cone_prior.py) and | cone bin + predicted octant from the rings above / below (the gain of the graph-defined order),
plus the same with only the ring above (as a raster order would allow) to separate interpolation from extrapolation.

  python scripts/analysis/laser_split_gain.py --frames 10 --stride 400 --posq 4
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
from cone_prior import level_nodes  # noqa: E402
from pcc.lattice.sensor import fit_sensor, read_lattice, redo_motion, tproxy, undo_motion  # noqa: E402
from ray_model import ent  # noqa: E402

OFF_MM = 131072.0


def frame(path, posq, levels, B):
    p, laser = read_lattice(path)
    m, a, c = fit_sensor(p, laser, sub=24)
    vox = np.round((p * 1000 + OFF_MM) / posq).astype(np.int64)
    out = {}
    for b in levels:
        s = B - b
        nodes, occ = level_nodes(vox, s)
        size = (1 << s) * posq / 1000.0
        lo = (nodes.astype(np.float64) * (1 << s) * posq - posq / 2 - OFF_MM) / 1000.0
        cen = lo + size / 2
        t = tproxy(np.arctan2(cen[:, 1], cen[:, 0]))
        qc = undo_motion(m, cen, t)
        rc = np.hypot(qc[:, 0], qc[:, 1])
        g = qc[:, 2:3] - (a[None] * rc[:, None] + c[None])
        k = np.abs(g).argmin(1)
        near = np.abs(g[np.arange(len(k)), k]) < size                       # the cone passes close to the node
        # cone bin (z prior, as cone_prior.py): height of the cone at the centre column in node units
        f = np.clip(((a[k] * rc + c[k]) - (qc[:, 2] - size / 2)) / size, -0.01, 1.01)
        fbin = np.where(near, np.clip((f * 8).astype(int), 0, 7), -1)
        # decoded children of every node: mean child centre (sensor frame) -> range on its own cone
        child = (vox >> (s - 1))
        ck = (child[:, 0] << 42) | (child[:, 1] << 21) | child[:, 2]
        uc, ic = np.unique(ck, return_index=True)
        cc = child[ic]
        cpar = cc >> 1
        pk = (cpar[:, 0] << 42) | (cpar[:, 1] << 21) | cpar[:, 2]
        nk = (nodes[:, 0] << 42) | (nodes[:, 1] << 21) | nodes[:, 2]
        order = np.argsort(nk)
        pidx = order[np.searchsorted(nk[order], pk)]
        cmeters = (cc.astype(np.float64) * (1 << (s - 1)) * posq + ((1 << (s - 1)) - 1) * posq / 2 - OFF_MM) / 1000.0
        qcc = undo_motion(m, cmeters, tproxy(np.arctan2(cmeters[:, 1], cmeters[:, 0])))
        rch = np.zeros(len(nodes))
        np.add.at(rch, pidx, np.hypot(qcc[:, 0], qcc[:, 1]))
        nch = np.bincount(pidx, minlength=len(nodes))
        rdec = rch / np.maximum(nch, 1)                                     # decoded horizontal range of the node
        az = np.mod(np.arctan2(qc[:, 1], qc[:, 0]), 2 * np.pi)
        isB = near & (k % 2 == 1)
        isA = near & (k % 2 == 0)
        # nearest A node on laser k +- 1 by azimuth (within 3 firing steps)
        A_idx = np.where(isA)[0]
        key = k[A_idx] * 10.0 + az[A_idx]
        so = np.argsort(key)
        A_idx, key = A_idx[so], key[so]

        def nearest(kk, aa):
            q = kk * 10.0 + aa
            j = np.clip(np.searchsorted(key, q), 1, len(key) - 1)
            cand = np.stack([j - 1, j], 1)
            d = np.abs(key[cand] - q[:, None])
            best = cand[np.arange(len(q)), d.argmin(1)]
            ok = d.min(1) < 3 * 3.2e-3
            return A_idx[best], ok

        Bi = np.where(isB & (nch == 1))[0]                                  # B nodes with one occupied child
        up, okU = nearest(k[Bi] - 1, az[Bi])
        dn, okD = nearest(k[Bi] + 1, az[Bi])
        sym = occ[Bi]

        def pred_oct(r):
            # point on the B node's cone at the node's azimuth with horizontal range r -> child octant
            qs = np.c_[r * np.cos(az[Bi]), r * np.sin(az[Bi]), a[k[Bi]] * r + c[k[Bi]]]
            pf = redo_motion(m, qs, t[Bi])
            rel = (pf - lo[Bi]) / size
            bits = (rel >= 0.5).astype(int)
            inside = ((rel >= 0) & (rel < 1)).all(1)
            return np.where(inside, bits[:, 0] * 4 + bits[:, 1] * 2 + bits[:, 2], 8)

        both = okU & okD
        p_int = np.where(both, pred_oct(np.where(both, 0.5 * (rdec[up] + rdec[dn]), rc[Bi])), 9)
        p_up = np.where(okU, pred_oct(np.where(okU, rdec[up], rc[Bi])), 9)
        ctx0 = fbin[Bi]
        out[b] = dict(nB=int(len(Bi)), share_both=float(both.mean()),
                      H_cone=ent(sym, ctx0), H_cone_interp=ent(sym, np.c_[ctx0, p_int]),
                      H_cone_above=ent(sym, np.c_[ctx0, p_up]), H_marg=ent(sym))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    B = {4.0: 16, 16.0: 14, 64.0: 12}[args.posq]
    levels = [b for b in (13, 14, 15) if b < B]
    files = sorted((ROOT / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))[::args.stride][: args.frames]
    acc = {}
    for f in files:
        for b, v in frame(str(f), args.posq, levels, B).items():
            acc.setdefault(b, []).append(v)
    summ = {}
    for b, vs in acc.items():
        w = np.array([v["nB"] for v in vs], dtype=np.float64)
        summ[b] = {kk: float(np.average([v[kk] for v in vs], weights=w)) for kk in vs[0] if kk != "nB"}
        d = summ[b]
        print(f"b{b}: group B single-child nodes {int(w.sum())}, both rings found {d['share_both']:.2f}; H(child) "
              f"{d['H_marg']:.3f} | cone {d['H_cone']:.3f} | cone + ring above {d['H_cone_above']:.3f} | "
              f"cone + rings above and below {d['H_cone_interp']:.3f} bits/node", flush=True)
    if args.out:
        o = ROOT / args.out
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
