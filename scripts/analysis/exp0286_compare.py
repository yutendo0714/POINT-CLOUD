"""EXP-0286 (HB-221, 2026-12-23): the current encoder (A) against the canonical renormalisation (B) on the same dev
frames - real bytes from scripts/lattice/real_codec.py (outputs/runs/EXP-0286/{A,B}_q*.json). The criteria were fixed
before in docs/experiments/EXP-0286_canon_renorm_dev_real.md: adopt if the geometric mean over the rates of the B / A
ratio of the frames' mean bpp is <= -0.3%, B is lower on >= 80% of the frame-rate pairs and every decoded B stream is
lossless; reject if the geometric mean is > -0.1%; otherwise decide with the user.

  python scripts/analysis/exp0286_compare.py [--dir outputs/runs/EXP-0286]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def rows(d: Path, v: str) -> dict:
    out = {}
    for f in sorted(d.glob(f"{v}_q*.json")):
        for r in json.loads(f.read_text()):
            out[(float(r["posq"]), r["seq"], r["frame"])] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/runs/EXP-0286")
    ap.add_argument("--out", default=None)
    ap.add_argument("--variant", default="B", help="B (lat_canon 1) or C (lat_canon 2, added 2026-12-23 19:45); "
                                                   "IC with --ref IA: the inter form 0256")
    ap.add_argument("--ref", default="A")
    ap.add_argument("--frames", type=int, default=6, help="frames per rate of a complete comparison (nuScenes: 8)")
    ap.add_argument("--ref-dir", default=None, help="the reference rows' directory (default --dir), e.g. EXP-0287 "
                                                    "against EXP-0286's form C")
    a = ap.parse_args()
    d = ROOT / a.dir
    A, B = rows(ROOT / (a.ref_dir or a.dir), a.ref), rows(d, a.variant)
    keys = sorted(set(A) & set(B))
    if not keys:
        print("no common rows yet")
        return
    rates = sorted({k[0] for k in keys})
    res, ratios, lower, n = {}, [], 0, 0
    for q in rates:
        ks = [k for k in keys if k[0] == q]
        a_, b_ = np.array([A[k]["bpp"] for k in ks]), np.array([B[k]["bpp"] for k in ks])
        ra = lambda key: float(np.mean([A[k][key] for k in ks]))                     # noqa: E731
        rb = lambda key: float(np.mean([B[k][key] for k in ks]))                     # noqa: E731
        r = float(b_.mean() / a_.mean())
        ratios.append(r)
        lower += int((b_ < a_).sum())
        n += len(ks)
        res[q] = dict(frames=len(ks), A=float(a_.mean()), B=float(b_.mean()), change_pct=100 * (r - 1),
                      lower=int((b_ < a_).sum()), range_A=ra("range_bpp"), range_B=rb("range_bpp"),
                      lateral_A=ra("lateral_bpp"), lateral_B=rb("lateral_bpp"),
                      moved_A=ra("moved"), moved_B=rb("moved"), resplit_A=ra("resplit"), resplit_B=rb("resplit"),
                      enc_s_A=ra("enc_s"), enc_s_B=rb("enc_s"))
        print(f"posQ {q:g}: {len(ks)} frames, A {a_.mean():.4f} -> B {b_.mean():.4f} bpp ({100 * (r - 1):+.2f}%, lower "
              f"on {(b_ < a_).sum()} / {len(ks)}); range {ra('range_bpp'):.4f} -> {rb('range_bpp'):.4f}, lateral "
              f"{ra('lateral_bpp'):.4f} -> {rb('lateral_bpp'):.4f}; moved {ra('moved'):.0f} -> {rb('moved'):.0f}, "
              f"resplit {ra('resplit'):.0f} -> {rb('resplit'):.0f}; encode {ra('enc_s'):.0f} -> {rb('enc_s'):.0f} s")
    gm = 100 * (float(np.exp(np.mean(np.log(ratios)))) - 1)
    dec = [B[k].get("lossless") for k in keys if B[k].get("lossless") is not None]
    print(f"geometric mean over {len(rates)} rates: {gm:+.3f}%; B lower on {lower} / {n} frame-rate pairs; "
          f"decoded B streams lossless: {sum(bool(x) for x in dec)} / {len(dec)}")
    full = len(rates) == 5 and n == 5 * a.frames
    if not full:
        verdict = "partial (not read)"
    elif gm <= -0.3 and lower >= 0.8 * n and dec and all(dec):
        verdict = "adopt"
    elif gm > -0.1:
        verdict = "reject"
    else:
        verdict = "in between (decide with the user)"
    print(f"reading (fixed before): {verdict}")
    if a.out:
        (ROOT / a.out).write_text(json.dumps(dict(rates={str(k): v for k, v in res.items()}, geomean_pct=gm,
                                                  lower=lower, pairs=n, lossless=dec, verdict=verdict), indent=1))


if __name__ == "__main__":
    main()
