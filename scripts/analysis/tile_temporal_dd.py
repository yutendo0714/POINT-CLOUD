"""Where the previous scan recovers the tiling's loss (ANA-0024 / the 2026-12-17 review, section 4 (1)): per point of
dev frames (08), the difference of differences
    DD = (bits under 0217 - bits under 0213) - (bits under 0222 - bits under 0220)
(0213 intra, 0217 intra + sectors 8 + 8 bands, 0220 + previous scan, 0222 + previous scan + the same tiles; all dev
models, the model's estimate of range + lateral). DD > 0: with the previous scan the tiles cost less there. Regions:
the band-head lasers (8, 16, ..., 56), the sector-start returns (the first 3 returns of each (laser, sector) chain, the
others in the band heads excluded), and the interior.

  nice -n 19 env OMP_NUM_THREADS=2 python scripts/analysis/tile_temporal_dd.py --n 21
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import UNIT, build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback, with_messages  # noqa: E402

RUNS = {"intra": "EXP-0213", "intra_tiles": "EXP-0217", "inter": "EXP-0220", "inter_tiles": "EXP-0222"}
HEADS = [8, 16, 24, 32, 40, 48, 56]
REGIONS = ["band heads", "sector starts", "interior"]


def load(run):
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    return model, kw, fb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=21)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-0024/tile_temporal_dd.json")
    ap.add_argument("--runs", default=None, help="2026-12-21 (ANA-0026): role=run,... e.g. intra=EXP-0254,"
                    "intra_tiles=EXP-0255,inter=EXP-0265,inter_tiles=EXP-0256 (the final configurations' dev models)")
    a = ap.parse_args()
    runs = dict(RUNS, **dict(x.split("=") for x in a.runs.split(","))) if a.runs else RUNS
    models = {k: load(r) for k, r in runs.items()}
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 200)][: a.n]
    acc = {f"{q:g}": {r: {"n": 0, "d_intra": 0.0, "d_inter": 0.0, "base": 0.0} for r in REGIONS} for q in a.posq}
    with torch.no_grad():
        for i, f in enumerate(files):
            bits = {}
            region = None
            for q in a.posq:
                for k, (model, kw, fb) in models.items():
                    b = collate([frames_for([f], kw)[0]])
                    ctx = with_feedback(build_context(b, q, **kw), fb, b, q, kw)
                    if getattr(model, "messages", False):          # HB-181's models (the round-1220 dev models)
                        ctx = with_messages(ctx, model)
                    bits[(k, q)] = model(ctx).double().numpy()
                    if region is None:
                        laser = b["laser"].numpy()
                        nom = (b["th0"] + UNIT * b["u"]).numpy()
                        sec = np.clip(np.floor(8 * np.mod(nom - math.pi, 2 * math.pi) / (2 * math.pi)), 0, 7).astype(int)
                        start = np.zeros(len(laser), dtype=bool)
                        for k_ in np.unique(laser):
                            idx = np.where(laser == k_)[0]
                            for s_ in range(8):
                                ch = idx[sec[idx] == s_]
                                start[ch[:3]] = True
                        head = np.isin(laser, HEADS)
                        region = np.where(head, 0, np.where(start, 1, 2))
                d_intra = bits[("intra_tiles", q)] - bits[("intra", q)]
                d_inter = bits[("inter_tiles", q)] - bits[("inter", q)]
                for r_, name in enumerate(REGIONS):
                    m = region == r_
                    e = acc[f"{q:g}"][name]
                    e["n"] += int(m.sum())
                    e["d_intra"] += float(d_intra[m].sum())
                    e["d_inter"] += float(d_inter[m].sum())
                    e["base"] += float(bits[("intra", q)][m].sum())
            print(f"[{i + 1}/{len(files)}] {Path(f).stem}", flush=True)
    print("\nthe tiles' extra bits without / with the previous scan, per region (share of all points; % of the region's "
          "intra bits); DD = recovered bits")
    for q, regs in acc.items():
        tot_i = sum(v["d_intra"] for v in regs.values())
        tot_t = sum(v["d_inter"] for v in regs.values())
        n_all = sum(v["n"] for v in regs.values())
        print(f"posQ {q}: tiles cost {tot_i / n_all:.4f} bit/pt without, {tot_t / n_all:.4f} with the previous scan "
              f"(recovered {100 * (1 - tot_t / tot_i):.0f}%)")
        for name, v in regs.items():
            dd = v["d_intra"] - v["d_inter"]
            print(f"   {name:13s} points {100 * v['n'] / n_all:5.1f}%: without {v['d_intra'] / max(v['n'], 1):+.4f}, with "
                  f"{v['d_inter'] / max(v['n'], 1):+.4f} bit/pt; share of the tiles' cost {100 * v['d_intra'] / tot_i:5.1f}% -> "
                  f"{100 * v['d_inter'] / tot_t:5.1f}%; share of the recovery {100 * dd / (tot_i - tot_t):5.1f}%")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(acc, indent=1))


if __name__ == "__main__":
    main()
