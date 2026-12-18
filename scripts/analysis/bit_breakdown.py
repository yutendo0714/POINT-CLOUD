"""ANA-0022 NEXT-03 (2026-12-14): where the lattice's bits go, per point, on the test frames - by the kind of point
along its laser (the range change from the laser's previous return: smooth < 1%, slope 1-10%, step > 10%, or the
laser's first return), by range band, and by the local density (returns of the laser per degree of azimuth around it).
Per point: the model's range and lateral bits (model.last_parts), as the estimate of the voxel-lossless condition.
The starting point of HB-160 (surface-level mixtures): which points carry the bits, and how far above the noise floor.

  python scripts/analysis/bit_breakdown.py --run EXP-0192 --posq 4 16 --stride 500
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0192")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0])
    ap.add_argument("--stride", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seqs", default="test", help="test (11-21) or a dev sequence list, e.g. 08 (ADR-0018: dev models on 08)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--row-key", default=None, choices=["nominal", "decoded"],
                    help="HB-170 (2026-12-18): the rows-above windows by nominal / decoded azimuths (default: the model's)")
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    if a.row_key:
        kw = dict(kw, row_key=a.row_key)
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    seqs = lidar.KITTI_TEST if a.seqs == "test" else a.seqs.split(",")
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", seqs, a.stride)]
    ds = frames_for(files, kw)
    acc = {f"{q:g}": {"kind": [], "band": [], "dens": [], "par": [], "kpar": [], "klpar": [], "lz": [], "rng": [], "lat": []} for q in a.posq}
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            p = b["p"].numpy()
            laser = b["laser"].numpy()
            u = b["u"].numpy()
            r = np.linalg.norm(p, axis=1)
            prev_same = np.r_[False, laser[1:] == laser[:-1]]
            rel = np.full(len(p), np.inf)
            rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
            kind = np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2)))
            band = np.digitize(r, [10.0, 20.0, 40.0])
            # density: returns of the laser within +-0.5 deg of azimuth (u in 0.09-deg units: +-5.5 units)
            dens = np.zeros(len(p))
            for k in np.unique(laser):
                s = np.where(laser == k)[0]
                uk = u[s]
                lo = np.searchsorted(uk, uk - 5.5)
                hi = np.searchsorted(uk, uk + 5.5, side="right")
                dens[s] = hi - lo
            dbin = np.digitize(dens, [6, 10])                    # sparse / middle / full (about 11 firings)
            # parity of the return within its laser (the passes of the firing-parity order, EXP-0148), and kind x parity
            starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
            idx_in = np.arange(len(p)) - np.repeat(starts, np.diff(np.r_[starts, len(p)]))
            par = idx_in % 2
            kpar = kind * 2 + par
            klpar = kind * 2 + laser % 2                         # kind x laser parity (the passes of EXP-0166)
            bd = {k: v.to(a.device) for k, v in b.items()}
            for q in a.posq:
                bits = model(with_messages(with_feedback(build_context(bd, q, **kw), fb, bd, q, kw), model))
                if model.last_parts is None:                      # models without the lateral part (0142 / 0143)
                    rng, lat = bits.detach().double().cpu().numpy(), np.zeros(len(p))
                else:
                    rng, lat = (x.cpu().numpy() for x in model.last_parts)
                d = acc[f"{q:g}"]
                d["kind"].append(kind)
                d["band"].append(band)
                d["dens"].append(dbin)
                d["par"].append(par)
                d["kpar"].append(kpar)
                d["klpar"].append(klpar)
                d["lz"].append(np.minimum(laser, 63))
                d["rng"].append(rng)
                d["lat"].append(lat)
            if i % 10 == 0:
                print(i, flush=True)
    out = {}
    names = dict(kind=["smooth <1%", "slope 1-10%", "step >10%", "first of laser"],
                 band=["<10 m", "10-20 m", "20-40 m", ">40 m"], dens=["sparse", "middle", "full"],
                 par=["even return", "odd return"],
                 kpar=["smooth even", "smooth odd", "slope even", "slope odd", "step even", "step odd", "first even", "first odd"],
                 klpar=["smooth even laser", "smooth odd laser", "slope even laser", "slope odd laser", "step even laser",
                        "step odd laser", "first even laser", "first odd laser"],
                 lz=[f"laser {k}" for k in range(64)])
    for q, d in acc.items():
        rng, lat = np.concatenate(d["rng"]), np.concatenate(d["lat"])
        tot = rng + lat
        out[q] = {}
        print(f"\nposQ {q}: {len(tot)} points, mean {tot.mean():.3f} bits (range {rng.mean():.3f}, lateral {lat.mean():.3f})")
        for key in ("kind", "band", "dens", "par", "kpar", "klpar", "lz"):
            lab = np.concatenate(d[key])
            rows = []
            for c, name in enumerate(names[key]):
                m = lab == c
                if not m.any():
                    continue
                rows.append(dict(cls=name, share=float(m.mean()), bits=float(tot[m].mean()), range=float(rng[m].mean()),
                                 lateral=float(lat[m].mean()), bit_share=float(tot[m].sum() / tot.sum())))
                print(f"  {key:5s} {name:15s} points {m.mean():6.1%}  bits {tot[m].mean():6.2f} (range {rng[m].mean():5.2f}, "
                      f"lateral {lat[m].mean():4.2f})  share of bits {tot[m].sum() / tot.sum():6.1%}")
            out[q][key] = rows
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
