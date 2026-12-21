"""HB-207 dev evaluation (2026-12-21, GPU): the hybrid's octree part coded with and without the lattice part as context.

On the dev frames of the hybrid measurements (08 every 20th with a hybrid choice, every 4th: 51 frames) at posQ 32 / 64,
with HB-200's per-sector splits (the file-azimuth sectors, lambda 45, sec_choice_EXP-0254_s20_lam45_fr300.json), the
octree part's estimated bits under each model:
  name=weights            an octree model without the lattice context (0202, the trained control 0261, ...);
  name=weights:cond       a model trained with --cond-lattice: the lattice part (decoded first, lossless) goes to the
                          prior's "raw" cue with the identity pose at the frame's posQ.
The hybrid's total per frame uses the lattice part's real bytes and the container of the fixed HYB1 (base1, from
hybrid2_codec.py's lattice step) - the octree estimate's real / estimate ratio is +0.08-0.09% (final round).

  python scripts/analysis/hb207_eval.py --model 0202=outputs/runs/EXP-0202/model_final.pt \
      ctl=outputs/runs/EXP-0261/model_final.pt cond=outputs/runs/EXP-0262/model_final.pt:cond --ref ctl
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from laser_split_sectors import files_for  # noqa: E402

CHOICE = ROOT / "outputs/runs/ANA-HB199/sec_choice_EXP-0254_s20_lam45_fr300.json"
OUT = ROOT / "outputs/runs/ANA-HB207"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, help="name=weights[:cond]")
    ap.add_argument("--ref", default=None, help="the model the others are compared with")
    ap.add_argument("--cone-max-mm", type=float, default=512.0)
    ap.add_argument("--max-prev-mm", type=float, default=4096.0)
    ap.add_argument("--posq", type=float, nargs="+", default=[32.0, 64.0])
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--offset", type=int, default=0, help="the frames [offset::every] of the hybrid's dev frames (0: the "
                    "decision set; 1-3: disjoint sets for confirmations)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from finetune import hybrid_split, sensor_any, voxels
    from pcc.anypcc.model import UCMCone
    from pcc.lattice.sensor import read_lattice
    from torchsparse import SparseTensor
    models = {}
    for spec in a.model:
        name, w = spec.split("=", 1)
        flags = set(w.split(":", 1)[1].split("+")) if ":" in w else set()
        w = w.split(":", 1)[0]
        assert flags <= {"cond", "inter", "lat"}, flags
        cond, inter, lat = "cond" in flags, "inter" in flags, "lat" in flags
        m = UCMCone(64, 5, device="cuda", cone=True, max_node_mm=a.cone_max_mm,
                    prev="raw" if cond else ("both" if inter else None),
                    max_prev_mm=a.max_prev_mm if cond else 512.0, lat=lat)
        m.load_state_dict(torch.load(ROOT / w, map_location="cpu"))
        models[name] = (m.eval(), flags)
    ref = a.ref or next(iter(models))
    choice = json.loads(CHOICE.read_text())
    files = [f for f in files_for(20, "dev") if f in choice][a.offset:: a.every]
    if a.limit:
        files = files[: a.limit]
    base1 = {}                                       # the fixed HYB1's lattice part (real bytes + container)
    for p_ in glob.glob(str(ROOT / "outputs/runs/ANA-HB205/hyb2_lattice_EXP-0254_s*of4.json")):
        for r in json.loads(Path(p_).read_text()):
            if r["variant"] == "base1":
                base1[(r["frame"], float(r["posq"]))] = 8.0 * (r["lat_bytes"] + r["container"])
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for i, f in enumerate(files):
            xyz, laser = read_lattice(f)
            sensor = sensor_any(f, 0.0, with_prev=False)
            sensor_p = sensor_any(f, 0.0, with_prev=True) if any("inter" in fl for _, fl in models.values()) else None
            row = dict(file=f, frame=Path(f).stem, n=int(len(xyz)))
            for q in a.posq:
                keep = hybrid_split(xyz, laser, choice[f][f"{q:g}_16"]["Ls"])
                oct_ = xyz[~keep]
                C = voxels(oct_, q)
                r = dict(n_oct=int((~keep).sum()), vox_oct=int(len(C)), lat_bits=base1.get((row["frame"], q)))
                for name, (m, flags) in models.items():
                    if len(C) == 0:
                        r[name] = 0.0
                        continue
                    base_s = sensor_p if "inter" in flags else sensor
                    s = dict(base_s) if base_s is not None else dict(valid=False, rot=0.0)
                    if "cond" in flags:
                        s.update(prev=xyz[keep] if keep.any() else None, T=np.eye(4), prev_q=q)
                    if "inter" in flags and s.get("prev") is not None:
                        s["prev_q"] = q                      # the previous frame decoded at the same rate
                    if "lat" in flags:
                        s["lat"] = xyz[keep] if keep.any() else None
                    x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
                    r[name] = float(m(x, sensor=s, posq=q, return_bits=True))
                row[f"{q:g}"] = r
            rows.append(row)
            print(f"  {i + 1} / {len(files)} {row['frame']} ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"hb207_eval{a.tag}.json").write_text(json.dumps(rows))
    for q in a.posq:
        qs = f"{q:g}"
        n = np.array([r["n"] for r in rows], float)
        b0 = np.array([r[qs][ref] for r in rows])
        lat = np.array([r[qs]["lat_bits"] if r[qs]["lat_bits"] is not None else np.nan for r in rows])
        print(f"posQ {qs}: octree part under {ref} {np.mean(b0 / n):.4f} bpp; hybrid total (base1 lattice + {ref}) "
              f"{np.nanmean((lat + b0) / n):.4f} bpp")
        for name in models:
            if name == ref:
                continue
            b = np.array([r[qs][name] for r in rows])
            rel_part = b.sum() / b0.sum() - 1
            tot_rel = (lat + b) / (lat + b0) - 1
            print(f"  {name}: octree part {np.mean(b / n):.4f} bpp ({100 * rel_part:+.2f}% of the part, lower on "
                  f"{100 * np.mean(b < b0):.0f}% of frames); hybrid total {100 * (np.nanmean((lat + b) / n) / np.nanmean((lat + b0) / n) - 1):+.2f}% "
                  f"(median {100 * np.nanmedian(tot_rel):+.2f}%)")


if __name__ == "__main__":
    main()
