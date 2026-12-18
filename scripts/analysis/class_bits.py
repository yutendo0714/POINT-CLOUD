"""ANA-0024 4.16 (2026-12-19): which scene classes carry the lattice's bits (SemanticKITTI labels, analysis only).

Per point, the model's range and lateral bits (model.last_parts, as bit_breakdown.py) on dev frames of 08, grouped by
the point's SemanticKITTI class (data/semantickitti_labels, lower 16 bits of the label; the lattice frame keeps the
file's points in their native order, checked per frame) and crossed with the kind of point along its laser (smooth /
slope / step, the range change from the laser's previous return). Moving classes (252-259) are grouped separately.

  python scripts/analysis/class_bits.py --run EXP-0238 --posq 4 16 64 --stride 200 --out outputs/runs/ANA-0024/class_bits_0238.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback, with_messages  # noqa: E402

GROUPS = {
    "road / parking / sidewalk": [40, 44, 48, 49, 60],
    "terrain": [72],
    "building": [50],
    "fence / other structure": [51, 52],
    "vegetation": [70],
    "trunk / pole / sign": [71, 80, 81],
    "parked vehicles": [10, 11, 13, 15, 16, 18, 20],
    "people / riders": [30, 31, 32],
    "moving (252-259)": list(range(252, 260)),
    "unlabelled / outlier / other": [0, 1, 99],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0238")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--seqs", default="08")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", a.seqs.split(","), a.stride)]
    ds = frames_for(files, kw)
    lut = np.full(1 << 16, len(GROUPS) - 1, np.int64)
    names = list(GROUPS)
    for g, ids in enumerate(GROUPS.values()):
        lut[ids] = g
    acc = {f"{q:g}": {"rng": [], "lat": []} for q in a.posq}
    grp_all, kind_all = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            f = Path(files[i])
            raw = np.fromfile(f, dtype=np.float32).reshape(-1, 4)
            lab = np.fromfile(ROOT / "data/semantickitti_labels/sequences" / f.parent.parent.name / "labels"
                              / (f.stem + ".label"), dtype=np.uint32) & 0xFFFF
            b = collate([ds[i]])
            p = b["p"].numpy()
            assert len(p) == len(raw) == len(lab) and np.allclose(p, raw[:, :3].astype(np.float64), atol=1e-6), f
            laser = b["laser"].numpy()
            r = np.linalg.norm(p, axis=1)
            prev_same = np.r_[False, laser[1:] == laser[:-1]]
            rel = np.full(len(p), np.inf)
            rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
            kind_all.append(np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2))))
            grp_all.append(lut[lab])
            bd = {k_: v.to(a.device) for k_, v in b.items()}
            for q in a.posq:
                model(with_messages(with_feedback(build_context(bd, q, **kw), fb, bd, q, kw), model))
                rng, lat = (x.cpu().numpy() for x in model.last_parts)
                acc[f"{q:g}"]["rng"].append(rng)
                acc[f"{q:g}"]["lat"].append(lat)
            print(i, len(p), flush=True)
    grp, kind = np.concatenate(grp_all), np.concatenate(kind_all)
    out = {}
    for q, d in acc.items():
        rng, lat = np.concatenate(d["rng"]), np.concatenate(d["lat"])
        tot = rng + lat
        rows = []
        print(f"\nposQ {q}: {len(tot)} points, {tot.mean():.3f} bits/pt")
        print(f"  {'class':30s} {'points':>7s} {'bits':>6s} {'range':>6s} {'lat':>5s} {'share':>6s} | smooth / slope / step share of the class, "
              "and their bits")
        for g, name in enumerate(names):
            m = grp == g
            if not m.any():
                continue
            ks = [float((kind[m] == k).mean()) for k in range(3)]
            kb = [float(tot[m & (kind == k)].mean()) if (m & (kind == k)).any() else None for k in range(3)]
            row = dict(cls=name, share=float(m.mean()), bits=float(tot[m].mean()), range=float(rng[m].mean()),
                       lateral=float(lat[m].mean()), bit_share=float(tot[m].sum() / tot.sum()), kind_share=ks, kind_bits=kb)
            rows.append(row)
            print(f"  {name:30s} {m.mean():7.1%} {tot[m].mean():6.2f} {rng[m].mean():6.2f} {lat[m].mean():5.2f} "
                  f"{row['bit_share']:6.1%} | {ks[0]:4.0%} / {ks[1]:4.0%} / {ks[2]:4.0%} at "
                  + " / ".join(f"{x:5.2f}" if x is not None else "  -  " for x in kb))
        out[q] = rows
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
