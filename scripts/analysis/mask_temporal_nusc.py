"""HB-208 first pass (2026-12-21): nuScenes' return masks (the LATN step stream: which firings of each laser returned a
scene point; 0.388 bpp on the 31 test frames of 0205, the same at every posQ, ~17% of the inter lattice's bits at posQ
64) with the previous sweep (0.05 s earlier, the 20 Hz stream of HB-154) as context: the acquisition graph's temporal
edges between the nodes (laser, firing) of consecutive sweeps.

Context sets on the same masks (the ideal adaptive code length, KT per context and frame, symbols in coding order;
the coder's set as in mask_context_firstpass.py):
  coder           (own previous 2 bits, the laser above at the same and the next firing, laser group)
  + t0 / + t0 t1  the previous sweep's own mask at the same firing (and the next), aligned by the file's firing
                  index (sensor frame, no motion; a proxy for the decoder's alignment by the start azimuths)
  + b0 / + b0 b1  the previous sweep's points moved by the relative pose and placed on this sweep's lasers
                  (pcc.lattice.context.prev_placement, the temporal slots' placement; decoded at --posq)
  + n3            the number of placed points within +-1 firing (0 / 1 / 2+)

  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/mask_temporal_nusc.py --stride 120
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from mask_context_firstpass import ctx_features, masks_of  # noqa: E402
from pcc.data import nuscenes  # noqa: E402
from pcc.lattice.context import prev_placement  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.data_nuscenes import N_RINGS, NuScenesLatticeFrames, mirrored_sensor  # noqa: E402
from pcc.lattice.sensor import undo_motion  # noqa: E402

SETS = {
    "coder (p1 p2 u0 u1 grp)": ("p1", "p2", "u0", "u1", "grp"),
    "+ t0 (prev sweep, same firing)": ("p1", "p2", "u0", "u1", "grp", "t0"),
    "+ t0 t1": ("p1", "p2", "u0", "u1", "grp", "t0", "t1"),
    "+ b0 (placed, same firing)": ("p1", "p2", "u0", "u1", "grp", "b0"),
    "+ b0 b1": ("p1", "p2", "u0", "u1", "grp", "b0", "b1"),
    "+ n3 (placed within +-1)": ("p1", "p2", "u0", "u1", "grp", "n3"),
    "+ b0 n3": ("p1", "p2", "u0", "u1", "grp", "b0", "n3"),
    "+ t0 b0": ("p1", "p2", "u0", "u1", "grp", "t0", "b0"),
    "+ bm b0 b1": ("p1", "p2", "u0", "u1", "grp", "bm", "b0", "b1"),
    "+ b0 b1, no u1": ("p1", "p2", "u0", "grp", "b0", "b1"),
    "+ c0 c1 (prev masks by f0)": ("p1", "p2", "u0", "u1", "grp", "c0", "c1"),
    "+ y0 y1 (by f0, yaw shift)": ("p1", "p2", "u0", "u1", "grp", "y0", "y1"),
    "+ y0 y1, no u1": ("p1", "p2", "u0", "grp", "y0", "y1"),
    "+ ym y0 y1": ("p1", "p2", "u0", "u1", "grp", "ym", "y0", "y1"),
    "+ y0 y1 b0": ("p1", "p2", "u0", "u1", "grp", "y0", "y1", "b0"),
}


def prev_masks_f0(pf: str, m: np.ndarray):
    """(c) / (d): the previous sweep's masks as its own coder aligned them (f0 from its start azimuths, frame_inputs'
    procedure) - the decoder of a 20 Hz stream keeps them. The previous sweep's motion is not cached (only keyframes
    have the sensor file): this keyframe's motion m stands in for it (0.05 s apart)."""
    xyz, ring, firing = nuscenes.read_scan(pf)
    nf = nuscenes.firings_per_ring(pf)
    xyz = xyz.copy()
    xyz[:, 1] = -xyz[:, 1]
    laser = (N_RINGS - 1 - ring).astype(np.int64)
    o = np.lexsort((firing, laser))
    xyz, laser, firing = xyz[o], laser[o], firing[o]
    q = undo_motion(m, xyz, firing / nf - 1.0)
    th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
    u = np.zeros(len(xyz))
    th0 = np.zeros(len(xyz))
    starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(xyz)]
    slopes = []
    for s_, e_ in zip(starts, ends):
        u[s_:e_] = firing[s_:e_] - firing[s_]
        th0[s_:e_] = th[s_]
        if e_ - s_ > 100:
            slopes.append(np.polyfit(u[s_:e_], np.unwrap(th[s_:e_]), 1)[0])
    th0 = np.angle(np.exp(1j * th0))
    unit = float(np.float32(np.median(slopes))) if slopes else 2 * np.pi / nf
    return masks_of(dict(laser=laser, u=u, th0=th0, unit=np.full(len(xyz), unit)))


def placed_counts(f: str, d: dict, masks, posq: float):
    """Per laser: the number of the previous sweep's placed points at each firing of this sweep's mask (index j from
    the laser's first return), or None at a scene's first sweep."""
    b = collate([NuScenesLatticeFrames([f], temporal=True)[0]])
    if b["pp"].shape[0] == 0:
        return None
    with torch.no_grad():
        _, _, lpp, azpp, _, _ = prev_placement(b, posq, dedup=True)
    lpp = lpp.numpy()
    azpp = azpp.numpy()
    unit = float(np.float32(np.asarray(d["unit"])[0]))
    laser = np.asarray(d["laser"])
    th0 = np.asarray(d["th0"])
    out = []
    for k, m in enumerate(masks):
        if m is None:
            out.append(None)
            continue
        th0k = th0[np.where(laser == k)[0][0]]
        jp = np.round((azpp[lpp == k] - th0k) / unit).astype(np.int64)
        L = len(m[1])
        cnt = np.bincount(jp[(jp >= 0) & (jp < L + 2)], minlength=L + 2)
        out.append(cnt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=120)
    ap.add_argument("--posq", type=float, default=4.0, help="the previous sweep as decoded at this posQ (placement)")
    ap.add_argument("--out", default="outputs/runs/ANA-HB208/mask_temporal_nusc.json")
    a = ap.parse_args()
    files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, a.stride)
    total = {name: 0.0 for name in SETS}
    npts, nfirst = 0, 0
    shifts = []
    per_frame = []
    for fi, f in enumerate(files):
        d = NuScenesLatticeFrames([f])[0]
        d = {k: v.numpy() for k, v in d.items()}
        masks = masks_of(d)
        n = len(d["laser"])
        npts += n
        pf, _ = nuscenes.prev_sweep(f)
        pmasks = None
        if pf is not None:
            # (a): the previous sweep's own masks by the file's firing index (both sweeps start near azimuth pi; the
            # coder aligns lasers by the start azimuths, f0 - first = 0..2 per frame on 8 val frames, so the
            # decodable alignment differs from this one by up to ~2 firings in some frames - a proxy; (b) is decodable)
            _, rg, fr_ = nuscenes.read_scan(pf)
            lz = N_RINGS - 1 - rg
            pmasks = []
            for k in range(N_RINGS):
                fk = fr_[lz == k]
                bm = np.zeros(int(fk.max()) + 2 if len(fk) else 1, dtype=np.int64)
                bm[fk] = 1
                pmasks.append((0, bm))
        pc = placed_counts(f, d, masks, a.posq) if pf is not None else None
        cm, shift = None, 0
        if pf is not None:
            cm = prev_masks_f0(pf, mirrored_sensor(f)[0])
            Tm = NuScenesLatticeFrames([f], temporal=True)[0]["T"].numpy()      # mirrored, previous -> this frame
            unit_ = float(np.float32(np.asarray(d["unit"])[0]))
            shift = int(np.round(math.atan2(Tm[1, 0], Tm[0, 0]) / unit_))
            shifts.append(shift)
        nfirst += pf is None
        counts = {name: defaultdict(lambda: [0.5, 0.5]) for name in SETS}   # KT per frame (the coder restarts)
        fr = {name: 0.0 for name in SETS}
        first_k = {k: int(d["first"][np.where(d["laser"] == k)[0][0]]) for k in range(len(masks)) if masks[k] is not None}
        for k, m in enumerate(masks):
            if m is None:
                continue
            f0k, bits = m
            pm = None if pmasks is None or k >= len(pmasks) else pmasks[k]
            pk = None if pc is None else pc[k]
            for j in range(1, len(bits)):
                feat = ctx_features(masks, k, j, bits)
                if pm is None:
                    feat["t0"] = feat["t1"] = 2
                else:
                    ix = first_k[k] + j - pm[0]
                    feat["t0"] = int(pm[1][ix]) if 0 <= ix < len(pm[1]) else 2
                    feat["t1"] = int(pm[1][ix + 1]) if 0 <= ix + 1 < len(pm[1]) else 2
                if cm is None or k >= len(cm) or cm[k] is None:
                    feat["c0"] = feat["c1"] = feat["y0"] = feat["y1"] = feat["ym"] = 2
                else:
                    g0, gb = cm[k]

                    def at(ix):
                        return int(gb[ix]) if 0 <= ix < len(gb) else 2
                    feat["c0"], feat["c1"] = at(f0k + j - g0), at(f0k + j + 1 - g0)
                    feat["ym"], feat["y0"], feat["y1"] = (at(f0k + j + o - shift - g0) for o in (-1, 0, 1))
                if pk is None:
                    feat["b0"] = feat["b1"] = feat["bm"] = feat["n3"] = 3
                else:
                    feat["bm"] = int(pk[j - 1] > 0)
                    feat["b0"] = int(pk[j] > 0)
                    feat["b1"] = int(pk[j + 1] > 0)
                    feat["n3"] = min(int(pk[j - 1] > 0) + int(pk[j] > 0) + int(pk[j + 1] > 0), 2)
                s = int(bits[j])
                for name, keys in SETS.items():
                    c = counts[name][tuple(feat[x] for x in keys)]
                    L = -math.log2(c[s] / (c[0] + c[1]))
                    total[name] += L
                    fr[name] += L
                    c[s] += 1
        per_frame.append(dict(frame=Path(f).name, n=n, first=pf is None, **{nm: v / n for nm, v in fr.items()}))
        if fi % 10 == 0:
            print(fi, {nm: round(v / npts, 4) for nm, v in total.items()}, flush=True)
    base = total["coder (p1 p2 u0 u1 grp)"]
    print(f"{len(files)} frames ({nfirst} without a previous sweep), {npts} points, placement at posQ {a.posq:g}; "
          f"yaw shifts (firings): {dict(zip(*np.unique(shifts, return_counts=True)))}")
    res = {}
    for name, v in total.items():
        lower = sum(r[name] < r["coder (p1 p2 u0 u1 grp)"] for r in per_frame)
        print(f"{name:34s} {v / npts:.4f} bpp ({100 * (v / base - 1):+.1f}%), lower on {lower}/{len(per_frame)} frames")
        res[name] = dict(bpp=v / npts, rel=v / base - 1, frames_lower=lower)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(stride=a.stride, posq=a.posq, frames=len(files), points=npts, sets=res,
                                   per_frame=per_frame), indent=1))


if __name__ == "__main__":
    main()
