"""The real codec with and without a variant of its settings (2026-12-18; HB-175 head offsets, HB-176 lateral edge
mode, ...) on dev frames, same model (no retraining): bytes, losslessness (every stream decoded), and the stream's
own bits per item (range / lateral / head / steps).

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" python scripts/analysis/codec_variant_test.py \
      --run EXP-0228 --frames 08/000400 --posq 4 16 64 --variant '{"lat_edge": true}'
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
import pcc.lattice.codec as C  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import frames_for, load_config, make_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0228")
    ap.add_argument("--frames", nargs="+", default=["08/000400"])
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--max-laser", type=int, default=64)
    ap.add_argument("--lead", type=int, default=None)
    ap.add_argument("--base", default="{}", help="JSON overrides of both (e.g. head offsets already adopted)")
    ap.add_argument("--variant", default="{}", help="JSON overrides of the variant")
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    kw = dict(kw, **json.loads(a.base))
    kv = dict(kw, **json.loads(a.variant))
    lead = a.lead if a.lead is not None else (6 if int(kw.get("sectors", 0) or 0) > 1 else None)
    rows = []
    for fr in a.frames:
        seq, name = fr.split("/")
        f = str(ROOT / "data/semantickitti/sequences" / seq / "velodyne" / f"{name}.bin")
        b = collate([frames_for([f], kw)[0]])
        pv_all = b.get("pp")
        keep = b["laser"] < a.max_laser
        b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
        for q in a.posq:
            r = {"frame": fr, "posq": q}
            for nm, k_ in (("base", kw), ("variant", kv)):
                t = time.perf_counter()
                stream, se = C.encode(model, k_, b, q, None, lead=lead)
                ok = None
                if not a.no_decode:
                    pv = None
                    if k_.get("temporal") and pv_all is not None and len(pv_all):
                        pv = np.round((pv_all.numpy() * 1000.0 + OFF_MM) / q).astype(np.int64)
                    vox, _ = C.decode(model, k_, stream, None, lead=lead, prev_vox=pv)
                    vin = np.unique(np.round((b["p"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
                    ok = bool(np.array_equal(vin, np.unique(vox, axis=0)))
                n = se["n"]
                r[nm] = {"bpp": 8.0 * se["bytes"] / n, "lossless": ok, "s": round(time.perf_counter() - t, 1),
                         **{f"{k2}_bpp": v2 / n for k2, v2 in se["est_bits"].items()}}
            r["diff_pct"] = (r["variant"]["bpp"] / r["base"]["bpp"] - 1) * 100
            rows.append(r)
            print(f"{fr} posQ {q:g}: base {r['base']['bpp']:.4f} variant {r['variant']['bpp']:.4f} bpp "
                  f"({r['diff_pct']:+.3f}%), lossless {r['base']['lossless']} / {r['variant']['lossless']} | "
                  + " ".join(f"{k2[:-4]} {r['base'].get(k2, 0):.4f}->{r['variant'].get(k2, 0):.4f}"
                             for k2 in sorted(set(r["variant"]) | set(r["base"])) if k2.endswith("_bpp")), flush=True)
    for q in a.posq:
        d = [r["diff_pct"] for r in rows if r["posq"] == q]
        print(f"posQ {q:g}: mean {np.mean(d):+.3f}% over {len(d)} frames")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
