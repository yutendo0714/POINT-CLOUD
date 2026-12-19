"""HB-189 first pass (2026-12-19): should the lattice decode the lasers bottom-first?

The raster order decodes the top laser first, so every laser's vertical edges go to the lasers above it. Two asymmetries
could favour the other direction: (1) the first laser has no vertical context at all - now the top one (far objects,
buildings, trees), bottom-first the lowest one (the road a few metres away); (2) objects stand on the ground: their
lowest row continues the ground at the contact line (about the same range), while their top row is a depth jump against
the background. Top-first meets each object at its jump; bottom-first grows it from the contact.

Per point, the best decodable match among the laser's previous 8 returns (the chain, the same in both orders) and the
three rows on one side (row 1 offsets -6..+5, row 2 -4..+3, row 3 -2..+1 around the nearest return in azimuth, as the
model's windows): rows above (top-first, the coder now) or below (bottom-first). Reported per point kind, scene class
(SemanticKITTI, analysis only) and laser: the share matched within max(3 cm, 1%), and a graded proxy of the range bits,
log2(1 + best error / q) at q = 16 / 64 mm. True positions, no model (a first look: a model may use either side
differently).

  python scripts/analysis/order_dir_firstpass.py --stride 200 --out outputs/runs/ANA-0024/order_dir.json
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
from class_bits import GROUPS  # noqa: E402
from pcc.data import lidar  # noqa: E402
from pcc.lattice.data import LatticeFrames  # noqa: E402

ROWS = ((1, range(-6, 6)), (2, range(-4, 4)), (3, range(-2, 2)))


def best_rows(laser, u, r, sign, band=0):
    """Per point, the smallest |r_nb - r| over the row windows on one side (sign +1: the lasers above, l - o; -1: below).
    band > 0: only rows within the target's band of `band` consecutive lasers (the tiled configurations)."""
    best = np.full(len(r), np.inf)
    for l_ in np.unique(laser):
        s = np.where(laser == l_)[0]
        for o, offs in ROWS:
            if band and (l_ - sign * o) // band != l_ // band:
                continue
            sa = np.where(laser == l_ - sign * o)[0]
            if len(sa) == 0:
                continue
            pos = np.clip(np.searchsorted(u[sa], u[s]), 0, len(sa) - 1)
            for k in offs:
                jj = sa[np.clip(pos + k, 0, len(sa) - 1)]
                best[s] = np.minimum(best[s], np.abs(r[jj] - r[s]))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--seqs", default="08")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", a.seqs.split(","), a.stride)]
    ds = LatticeFrames(files)
    names = list(GROUPS)
    lut = np.full(1 << 16, len(GROUPS) - 1, np.int64)
    for g, ids in enumerate(GROUPS.values()):
        lut[ids] = g
    acc = {k: [] for k in ("kind", "grp", "laser", "r", "chain", "up", "down", "upb", "downb")}
    for i in range(len(ds)):
        b = ds[i]
        f = Path(files[i])
        p = b["p"].numpy() if hasattr(b["p"], "numpy") else np.asarray(b["p"])
        lab = np.fromfile(ROOT / "data/semantickitti_labels/sequences" / f.parent.parent.name / "labels"
                          / (f.stem + ".label"), dtype=np.uint32) & 0xFFFF
        assert len(lab) == len(p)
        laser = np.asarray(b["laser"])
        u = np.asarray(b["u"], dtype=np.float64)
        n = len(p)
        r = np.linalg.norm(p, axis=1)
        prev_same = np.r_[False, laser[1:] == laser[:-1]]
        rel = np.full(n, np.inf)
        rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
        kind = np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2)))
        ar = np.arange(n)
        chain = np.full(n, np.inf)
        for j in range(1, 9):
            idc = np.clip(ar - j, 0, n - 1)
            ok = (ar - j >= 0) & (laser[idc] == laser)
            chain = np.where(ok, np.minimum(chain, np.abs(r[idc] - r)), chain)
        up, down = best_rows(laser, u, r, +1), best_rows(laser, u, r, -1)
        upb, downb = best_rows(laser, u, r, +1, band=8), best_rows(laser, u, r, -1, band=8)
        for k, v in (("kind", kind), ("grp", lut[lab]), ("laser", laser), ("r", r), ("chain", chain), ("up", up),
                     ("down", down), ("upb", upb), ("downb", downb)):
            acc[k].append(v)
        print(i, n, flush=True)
    c = {k: np.concatenate(v) for k, v in acc.items()}
    tol = np.maximum(0.03, 0.01 * c["r"])
    top = np.minimum(c["chain"], c["up"])
    bot = np.minimum(c["chain"], c["down"])
    out = dict(n=int(len(top)))

    def summ(m):
        d = dict(points=float(m.mean()), hit_top=float((top[m] <= tol[m]).mean()),
                 hit_bottom=float((bot[m] <= tol[m]).mean()))
        for q in (16, 64):
            pt = np.log2(1.0 + np.minimum(top[m], 50.0) * 1000.0 / q)
            pb = np.log2(1.0 + np.minimum(bot[m], 50.0) * 1000.0 / q)
            d[f"proxy{q}_top"], d[f"proxy{q}_bottom"] = float(pt.mean()), float(pb.mean())
        return d

    def show(name, d):
        print(f"  {name:30s} {d['points']:6.1%} | hit top {d['hit_top']:6.1%}  bottom {d['hit_bottom']:6.1%} | "
              f"proxy q16 {d['proxy16_top']:.3f} -> {d['proxy16_bottom']:.3f} "
              f"({(d['proxy16_bottom'] / d['proxy16_top'] - 1) if d['proxy16_top'] else 0:+.1%}), q64 "
              f"{d['proxy64_top']:.3f} -> {d['proxy64_bottom']:.3f} "
              f"({(d['proxy64_bottom'] / d['proxy64_top'] - 1) if d['proxy64_top'] else 0:+.1%})")

    allm = np.ones(len(top), bool)
    print(f"{len(top)} points, {len(ds)} frames; top-first (chain + rows above) vs bottom-first (chain + rows below)")
    out["all"] = summ(allm)
    show("all", out["all"])
    print(" by kind along the laser:")
    for kk, nm in enumerate(["smooth (<1%)", "slope (1-10%)", "step (>10%)", "chain head"]):
        out[nm] = summ(c["kind"] == kk)
        show(nm, out[nm])
    print(" by class (SemanticKITTI, analysis only):")
    out["class"] = {}
    for g, nm in enumerate(names):
        m = c["grp"] == g
        if m.any():
            out["class"][nm] = summ(m)
            show(nm, out["class"][nm])
    print(" by laser (the first decoded laser has no rows: 0 top-first, 63 bottom-first):")
    out["laser"] = {}
    L = int(c["laser"].max()) + 1
    for lo, hi in ((0, 1), (1, 4), (4, 16), (16, 32), (32, 48), (48, 60), (60, 63), (63, 64)):
        m = (c["laser"] >= lo) & (c["laser"] < hi)
        if m.any():
            out["laser"][f"{lo}-{hi - 1}"] = summ(m)
            show(f"lasers {lo}-{hi - 1} of {L}", out["laser"][f"{lo}-{hi - 1}"])
    # bands of 8 lasers decoded in parallel (F2 / F4): a band's first laser has no rows. Top-first the heads are
    # 0, 8, ..., 56 (no rows above); bottom-first 7, 15, ..., 63 (no rows below). The band loss in the proxy: what the
    # heads lose against their own rows, over the whole frame's proxy with rows.
    out["bands8"] = {}
    print(" bands of 8 (heads lose their rows; share of the frame's proxy):")
    for q in (16, 64):
        pr = lambda x: np.log2(1.0 + np.minimum(x, 50.0) * 1000.0 / q)          # noqa: E731
        ch, pt, pb = pr(c["chain"]), pr(top), pr(bot)
        h_top = (c["laser"] % 8) == 0
        h_bot = (c["laser"] % 8) == 7
        tot_t = np.where(h_top, ch, pt).sum()                                    # top-first with bands
        tot_b = np.where(h_bot, ch, pb).sum()
        d = dict(untiled_top=float(pt.mean()), untiled_bottom=float(pb.mean()), bands_top=float(tot_t / len(pt)),
                 bands_bottom=float(tot_b / len(pb)), band_loss_top=float(tot_t / pt.sum() - 1),
                 band_loss_bottom=float(tot_b / pb.sum() - 1))
        out["bands8"][str(q)] = d
        print(f"  q{q}: untiled {d['untiled_top']:.4f} -> {d['untiled_bottom']:.4f} "
              f"({d['untiled_bottom'] / d['untiled_top'] - 1:+.2%}); bands of 8 {d['bands_top']:.4f} -> "
              f"{d['bands_bottom']:.4f} ({d['bands_bottom'] / d['bands_top'] - 1:+.2%}); band loss top-first "
              f"{d['band_loss_top']:+.2%}, bottom-first {d['band_loss_bottom']:+.2%}")
    print(" bands of 8, exact (rows only within the band); per band: top-first / bottom-first proxy sums:")
    out["bands8_exact"] = {}
    for q in (16, 64):
        pr = lambda x: np.log2(1.0 + np.minimum(x, 50.0) * 1000.0 / q)          # noqa: E731
        pt_b, pb_b = pr(np.minimum(c["chain"], c["upb"])), pr(np.minimum(c["chain"], c["downb"]))
        pt_u = pr(top)
        band = c["laser"] // 8
        per = []
        for bb in range(8):
            m = band == bb
            per.append((float(pt_b[m].sum()), float(pb_b[m].sum())))
        T, Bt = sum(x for x, _ in per), sum(y for _, y in per)
        mix = sum(min(x, y) for x, y in per)
        n_ = len(pt_b)
        d = dict(untiled_top=float(pt_u.mean()), bands_top=T / n_, bands_bottom=Bt / n_, bands_best_per_band=mix / n_,
                 per_band=[[x / n_, y / n_] for x, y in per])
        out["bands8_exact"][str(q)] = d
        print(f"  q{q}: untiled top-first {d['untiled_top']:.4f}; bands top-first {d['bands_top']:.4f} (band loss "
              f"{d['bands_top'] / d['untiled_top'] - 1:+.2%}), bottom-first {d['bands_bottom']:.4f} "
              f"({d['bands_bottom'] / d['bands_top'] - 1:+.2%} vs top-first), the better direction per band "
              f"{d['bands_best_per_band']:.4f} ({d['bands_best_per_band'] / d['bands_top'] - 1:+.2%})")
        print("     per band (lasers 8b..8b+7), bottom-first vs top-first: "
              + " ".join(f"b{bb} {y / x - 1:+.1%}" for bb, (x, y) in enumerate(per)))
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
