"""The final table from real bytes (ANA-0024 check C, the 2026-12-17 review section 5): per frame and rate, the
lattice's real bitstream (scripts/lattice/real_codec.py output; with the encoder's choices if run with --free) and the
octree's real bitstream with its side information written (scripts/anypcc/real_cone.py --write-side), on the same
frames. Reported separately, as the review asked:
  lattice only, octree only, a fixed rule (the lattice at posQ <= --rule-max, the octree above; decided on dev),
  and the per-frame choice (the smaller of the two + 1 bit per frame, the stream's coder flag; with the octree's
  first byte the flag is free in bytes, so the +1 bit is conservative),
with the official baselines (AnyPcc real bitstreams, ELiC estimate, G-PCC real) on the same frames, BD = geometric
mean over the five rates of the bpp ratios. Frames whose lattice bitstream was decoded are counted as checked.

  python scripts/analysis/real_tables.py --lattice outputs/runs/EXP-0239/real413_free_gpu.json \
      --octree outputs/runs/EXP-0202w/per_frame.json --set test --out outputs/runs/ANA-0024/real_table_f2.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from final_tables import RATES, SETS, rows_by_key  # noqa: E402


def lattice_rows(paths: list[str]) -> dict:
    out = {}
    for p in paths:
        for r in json.loads((ROOT / p).read_text()):
            out[(f"{r['seq']}/{r['frame']}", float(r["posq"]))] = r
    return out


def octree_rows(path: str) -> dict:
    out = {}
    for r in json.loads((ROOT / path).read_text()):
        p = Path(r["file"])
        out[(f"{p.parts[-3]}/{p.stem}", float(r["posq"]))] = r
    return out


def bd(a: dict, b: dict) -> float:
    return 100.0 * (math.exp(np.mean([math.log(a[q] / b[q]) for q in RATES])) - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", nargs="+", required=True, help="real_codec.py outputs (concatenated)")
    ap.add_argument("--octree", required=True, help="real_cone.py --write-side per_frame.json")
    ap.add_argument("--set", default="test", choices=list(SETS))
    ap.add_argument("--rule-max", type=float, default=32.0, help="fixed rule: the lattice up to this posQ (dev)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    S = SETS[a.set]
    lat, octr = lattice_rows(a.lattice), octree_rows(a.octree)
    frames = sorted({k[0] for k in lat} & {k[0] for k in octr})
    full = [f for f in frames if all((f, float(q)) in lat and (f, float(q)) in octr for q in RATES)]
    missing = len(frames) - len(full)
    print(f"{a.set}: {len(full)} frames with the lattice and the octree at all five rates ({missing} incomplete)")
    for (f, q), r in lat.items():
        o = octr.get((f, q))
        if o is not None:
            assert int(o["n_points"]) == int(r["n"]), (f, q, o["n_points"], r["n"])      # the same scan
    base = {}
    for name, path in (("AnyPcc official", S["anypcc"]), ("ELiC official", S["elic"]), ("G-PCC octree IDCM 1", S["gpcc"])):
        d = rows_by_key(path)
        base[name] = {q: float(np.mean([d[(f, float(q))] for f in full])) for q in RATES}
    rows = {}
    rows["lattice only (real)"] = {q: float(np.mean([lat[(f, float(q))]["bpp"] for f in full])) for q in RATES}
    rows["octree only (real, side written)"] = {q: float(np.mean([octr[(f, float(q))]["bpp"] for f in full])) for q in RATES}
    rows[f"fixed rule (lattice at posQ <= {a.rule_max:g})"] = {
        q: rows["lattice only (real)"][q] if q <= a.rule_max else rows["octree only (real, side written)"][q] for q in RATES}
    choice, share = {}, {}
    for q in RATES:
        v, s = [], []
        for f in full:
            lb, ob = lat[(f, float(q))]["bpp"], octr[(f, float(q))]["bpp"]
            v.append(min(lb, ob) + 1.0 / lat[(f, float(q))]["n"])
            s.append(lb < ob)
        choice[q], share[q] = float(np.mean(v)), float(np.mean(s))
    rows["per-frame choice (+1 bit)"] = choice
    checked = {q: sum(1 for f in full if lat[(f, float(q))].get("lossless") is True) for q in RATES}
    bad = [(f, q) for f in full for q in RATES if lat[(f, float(q))].get("lossless") is False]
    assert not bad, f"lattice frames that did not decode: {bad[:3]}"
    refs = list(base)
    print(f"{'':44s} " + " ".join(f"{q:>7}" for q in RATES) + "   " + "  ".join(f"vs {r.split()[0]:>7}" for r in refs))
    res = dict(frames=len(full), rows={}, bd={}, lattice_share=share, lattice_checked=checked)
    for name, m in list(base.items()) + list(rows.items()):
        bds = {r: bd(m, base[r]) for r in refs}
        res["rows"][name], res["bd"][name] = m, bds
        print(f"{name:44s} " + " ".join(f"{m[q]:7.3f}" for q in RATES) + "   " + "  ".join(f"{bds[r]:+9.1f}%" for r in refs))
    print(f"{'   lattice chosen':44s} " + " ".join(f"{100 * share[q]:6.0f}%" for q in RATES))
    print(f"lattice frames decoded and compared per rate: {checked}")
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
