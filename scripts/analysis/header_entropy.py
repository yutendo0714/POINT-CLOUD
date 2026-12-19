"""HB-194 (2026-12-19): how small can the lattice header's per-laser side information be?

The header (codec.header_bytes) sends, per laser, n_k (uint16), th0_k, a_k, c_k (int16 codes) - 8 bytes x 64 = 512 of
its ~548 bytes (0.035 bpp at ~123k points; 1.3% of the posQ 64 rate after HB-192). The cones are properties of the
sensor; th0_k - th0_0 is each laser's firing offset; n_k follows the scene. Here the same int16 codes (so the decoder's
values, the model's inputs and the payload are unchanged) are coded against constants fit on the training sequences:

  a_k, c_k   : residual from the laser's training median code (static per-laser constants of the sensor)
  th0_k      : th0_0 raw (16 bits), then (th0_k - th0_0) residual from its training median (wrapped)
  n_k        : residual from n_{k-1} (laser 0 raw)

Costs: (1) a signed Exp-Golomb code with the order chosen per field on the training frames; (2) the static
histogram's ideal code length (training histogram with add-one smoothing over the observed support, plus an escape).
Dev frames (08 every 10th) only report; nothing is fit on them.

  python scripts/analysis/header_entropy.py --h-off 0.026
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
from pcc.data import lidar  # noqa: E402
from pcc.lattice.codec import quant_side, side_scales  # noqa: E402
from pcc.lattice.data import LatticeFrames  # noqa: E402

SEQS = {"dev_train": ["00", "01", "02", "03", "04", "05", "06", "07", "09", "10"]}


def fields(f: str, h_off: float):
    ds = LatticeFrames([f], h_off=h_off)
    d = ds[0]
    laser = d["laser"].numpy()
    K = int(laser.max()) + 1
    if K != 64:
        return None
    th0 = np.array([d["th0"][laser == k][0].item() for k in range(K)])
    a = np.array([d["a"][laser == k][0].item() for k in range(K)])
    c = np.array([d["c"][laser == k][0].item() for k in range(K)])
    n = np.array([(laser == k).sum() for k in range(K)])
    ka, kc = side_scales(a, c)
    t, qa, qc = quant_side(th0, a, c, ka, kc)
    return dict(th0=t.astype(np.int64), a=qa.astype(np.int64), c=qc.astype(np.int64), n=n.astype(np.int64),
                ka=ka, kc=kc)


def wrap16(x):
    return (x + 32768) % 65536 - 32768


def residuals(F: dict, med: dict | None):
    th = F["th0"]
    r = {"th0_0": np.array([th[0]]),
         "dth0": wrap16(th[1:] - th[0]) - (0 if med is None else med["dth0"]),
         "a": F["a"] - (0 if med is None else med["a"]),
         "c": F["c"] - (0 if med is None else med["c"]),
         "dn": np.r_[F["n"][0], np.diff(F["n"])]}
    return r


def eg_bits(v: np.ndarray, k: int) -> np.ndarray:
    """Signed Exp-Golomb of order k (zigzag): bits per value."""
    z = np.where(v >= 0, 2 * v, -2 * v - 1).astype(np.float64)
    return 2 * np.floor(np.log2(z / 2 ** k + 1)) + 1 + k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h-off", type=float, default=0.026)
    ap.add_argument("--train-stride", type=int, default=50)
    ap.add_argument("--out", default="outputs/runs/ANA-HB194/header_entropy.json")
    a = ap.parse_args()
    root = ROOT / "data/semantickitti"
    tr = [str(f) for f in lidar.semantickitti_files(root, SEQS["dev_train"], a.train_stride)]
    dv = [str(f) for f in lidar.semantickitti_files(root, ["08"], 10)]
    T = [x for x in (fields(f, a.h_off) for f in tr) if x is not None and x["ka"] == 0 and x["kc"] == 0]
    D = [x for x in (fields(f, a.h_off) for f in dv) if x is not None]
    med = {"dth0": np.median(np.stack([wrap16(x["th0"][1:] - x["th0"][0]) for x in T]), 0).round().astype(np.int64),
           "a": np.median(np.stack([x["a"] for x in T]), 0).round().astype(np.int64),
           "c": np.median(np.stack([x["c"] for x in T]), 0).round().astype(np.int64)}
    RT = [residuals(x, med) for x in T]
    RD = [residuals(x, med) for x in D]
    out = {"train_frames": len(T), "dev_frames": len(D), "fields": {}}
    tot_now, tot_eg, tot_h = 0.0, 0.0, 0.0
    for fld in ("th0_0", "dth0", "a", "c", "dn"):
        vt = np.concatenate([r[fld] for r in RT])
        vd = np.concatenate([r[fld] for r in RD])
        per = len(vd) / len(RD)
        if fld == "th0_0":
            bits_eg = bits_h = 16.0 * per
            k = None
        else:
            k = int(np.argmin([eg_bits(vt, k).mean() for k in range(16)]))
            bits_eg = eg_bits(vd, k).mean() * per
            lo, hi = np.percentile(vt, [0.5, 99.5])
            sup = np.arange(int(lo), int(hi) + 1)
            cnt = np.array([(vt == s).sum() for s in sup], dtype=np.float64) + 1.0
            esc = 1.0
            p = cnt / (cnt.sum() + esc)
            pe = esc / (cnt.sum() + esc)
            idx = vd - int(lo)
            inside = (idx >= 0) & (idx < len(sup))
            b = np.where(inside, -np.log2(p[np.clip(idx, 0, len(sup) - 1)]), -np.log2(pe) + 16.0)
            bits_h = b.mean() * per
        now = 16.0 * per
        tot_now += now
        tot_eg += bits_eg
        tot_h += bits_h
        out["fields"][fld] = dict(per_frame=per, now_bits=now, eg_order=k, eg_bits=float(bits_eg), hist_bits=float(bits_h),
                                  dev_res_p50=float(np.median(np.abs(vd))), dev_res_p90=float(np.percentile(np.abs(vd), 90)))
        print(f"{fld:6s} x{per:4.0f}: now {now:7.1f} bits/frame, Exp-Golomb(k={k}) {bits_eg:7.1f}, static histogram "
              f"{bits_h:7.1f}  (|residual| p50 {np.median(np.abs(vd)):.0f}, p90 {np.percentile(np.abs(vd), 90):.0f})")
    npts = np.mean([x["n"].sum() for x in D])
    out.update(points=float(npts), now_bits=tot_now, eg_bits=tot_eg, hist_bits=tot_h)
    print(f"per-laser fields: now {tot_now:.0f} bits/frame ({tot_now / npts:.4f} bpp), Exp-Golomb {tot_eg:.0f} "
          f"({tot_eg / npts:.4f} bpp), static histogram {tot_h:.0f} ({tot_h / npts:.4f} bpp); dev mean {npts:.0f} points")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
