"""HB-217 / EXP-0276-0279 (2026-12-22): which cut does the time edge make up for? The analysis fixed in
docs/experiments/EXP-0276-0279_cut_types.md before the results (dev 08 every 10th scan, 408 frames, 5 rates, the
model's estimate, eval_final.json "val"):

  1. the tiles' loss: c_intra = BD(tiled / 0254), c_inter = BD(tiled / 0265) (BD = geometric mean over the rates of the
     ratio of the means, in %);
  2. the increase from doubling one kind of cut: bands  Delta_intra = c(0276) - c(0255), Delta_inter = c(0277) - c(0256);
                                                  sectors Delta_intra = c(0278) - c(0255), Delta_inter = c(0279) - c(0256);
  3. the share the time edge makes up: rho = 1 - Delta_inter / Delta_intra (bands and sectors);
  reading: support = rho_band >= 0.40 and rho_sector <= 0.15 with a difference >= 0.25; negative = |rho_band -
  rho_sector| < 0.10; in between otherwise; a kind whose Delta_intra < 0.3% is not read (rho unstable).
The per-region breakdown (step 4) is chain_head_breakdown.py; the wavefront steps (step 5) come from the real codec.

  python scripts/analysis/cut_types_table.py --out outputs/runs/ANA-HB217/cut_types.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def means(run: str) -> dict:
    d = json.loads((ROOT / "outputs/runs" / run / "eval_final.json").read_text())["val"]
    return {q: (float(np.mean(v["per_frame"])), np.asarray(v["per_frame"])) for q, v in d.items()}


def bd(run: dict, ref: dict) -> float:
    return float(100 * (np.exp(np.mean([np.log(run[q][0] / ref[q][0]) for q in ref])) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--untiled", nargs=2, default=["EXP-0254", "EXP-0265"], help="intra, inter")
    ap.add_argument("--tiled", nargs=2, default=["EXP-0255", "EXP-0256"], help="8 x 8: intra, inter")
    ap.add_argument("--bands", nargs=2, default=["EXP-0276", "EXP-0277"], help="8 sectors x 16 bands: intra, inter")
    ap.add_argument("--sectors", nargs=2, default=["EXP-0278", "EXP-0279"], help="16 sectors x 8 bands: intra, inter")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ref = {m: means(r) for m, r in zip(("intra", "inter"), a.untiled)}
    out = dict(runs=dict(untiled=a.untiled, tiled=a.tiled, bands=a.bands, sectors=a.sectors))
    c = {}
    for name, pair in (("tiled", a.tiled), ("bands", a.bands), ("sectors", a.sectors)):
        try:
            r = {m: means(x) for m, x in zip(("intra", "inter"), pair)}
        except FileNotFoundError as e:
            print(f"{name}: not available ({e.filename})")
            continue
        c[name] = {m: bd(r[m], ref[m]) for m in ("intra", "inter")}
        lower = {m: {q: float((r[m][q][1] > ref[m][q][1]).mean()) for q in ref[m]} for m in ("intra", "inter")}
        print(f"1. {name:8s} ({pair[0]} / {pair[1]}): c_intra {c[name]['intra']:+.2f}%, c_inter {c[name]['inter']:+.2f}%; "
              f"frames worse than untiled: intra " + " ".join(f"{v:.0%}" for v in lower['intra'].values())
              + ", inter " + " ".join(f"{v:.0%}" for v in lower["inter"].values()))
        out[f"c_{name}"] = c[name]
    rho = {}
    for kind in ("bands", "sectors"):
        if kind not in c or "tiled" not in c:
            continue
        di = c[kind]["intra"] - c["tiled"]["intra"]
        dt = c[kind]["inter"] - c["tiled"]["inter"]
        stable = di >= 0.3
        rho[kind] = 1 - dt / di if di != 0 else float("nan")
        print(f"2-3. doubling the {kind}: Delta_intra {di:+.2f}, Delta_inter {dt:+.2f} points; rho = {rho[kind]:.2f}"
              + ("" if stable else "  (Delta_intra < 0.3%: not read)"))
        out[f"delta_{kind}"] = dict(intra=di, inter=dt, rho=rho[kind], read=bool(stable))
    if "bands" in rho and "sectors" in rho:
        if not (out["delta_bands"]["read"] and out["delta_sectors"]["read"]):
            verdict = "not read (a Delta_intra below 0.3%)"
        elif rho["bands"] >= 0.40 and rho["sectors"] <= 0.15 and rho["bands"] - rho["sectors"] >= 0.25:
            verdict = "support"
        elif abs(rho["bands"] - rho["sectors"]) < 0.10:
            verdict = "negative"
        else:
            verdict = "in between"
        print(f"reading (fixed before the results): {verdict}")
        out["reading"] = verdict
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
