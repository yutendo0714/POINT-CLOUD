"""EXP-0189 summary (HB-144, 2026-12-10): the lattice encoder's symbol choices on the test frames, real bitstreams.

Reads outputs/runs/EXP-0189/*.json (real_codec.py --free rows; rows without --free are the plain encoder). The plain
encoder's value of a frame is its real run when there is one, else the same run's model estimate (range + lateral) +
the coded steps + the header (the real plain runs were +0.1% above that on 11 / 000250, posQ 32 / 64).
Prints a markdown table per frame and rate, the mean relative change per rate (the --lattice-scale of rate_switch.py).

  python scripts/analysis/free_choice_summary.py [--run EXP-0191]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0169", help="the lattice model (rows before 2026-12-10 20:20 carry no run: "
                    "free0182_* files are EXP-0182, the others EXP-0169)")
    args = ap.parse_args()
    rows = []
    for f in sorted((ROOT / "outputs/runs/EXP-0189").glob("*.json")):
        if f.name.startswith("free_est"):
            continue
        for r in json.loads(f.read_text()):
            r.setdefault("run", "EXP-0182" if f.name.startswith("free0182_") else "EXP-0169")
            rows.append(r)
    rows = [r for r in rows if r["run"] == args.run]
    free = {(r["seq"], r["frame"], int(r["posq"])): r for r in rows if r.get("free")}
    plain = {(r["seq"], r["frame"], int(r["posq"])): r for r in rows if not r.get("free")}
    out, rel = [], {}
    print("| frame | posQ | plain encoder | choices | change | lossless checked | moved / re-split |")
    print("|---|---|---|---|---|---|---|")
    for k in sorted(free, key=lambda k: (k[2], k[0])):
        r = free[k]
        if k in plain:
            b, tag = plain[k]["bpp"], ""
        else:
            b, tag = r["header_bpp"] + r["steps_bpp"] + r["est_range_bpp"] + r["est_lateral_bpp"], "*"
        d = r["bpp"] / b - 1
        rel.setdefault(k[2], []).append(d)
        ll = {True: "yes", False: "NO", None: "-"}[r["lossless"]]
        print(f"| {k[0]} / {k[1]} | {k[2]} | {b:.4f}{tag} | {r['bpp']:.4f} | {100 * d:+.2f}% | {ll} | "
              f"{r['moved']} / {r['resplit']} |")
    print()
    for q in sorted(rel):
        v = np.array(rel[q])
        print(f"posQ {q}: {len(v)} frames, mean {100 * v.mean():+.2f}% (min {100 * v.min():+.2f}%, max {100 * v.max():+.2f}%)")
    qs = [4, 8, 16, 32, 64]
    if all(q in rel for q in qs):
        print("--lattice-scale " + ",".join(f"{1 + np.mean(rel[q]):.4f}" for q in qs))


if __name__ == "__main__":
    main()
