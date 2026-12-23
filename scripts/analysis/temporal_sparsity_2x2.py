"""HB-209 / EXP-0269-0274 (2026-12-22): is the time edge worth more on a sparser sensor? The 2 x 2 of the same line
(0238 intra-64, 0274 inter-64, 0250 intra-32, 0269 inter-32; dev 08 every 10th scan, 408 frames, 5 rates), with the
analysis fixed in docs/experiments/EXP-0269-0274_temporal_sparsity.md before the results:

  1. all points: G_k = 100 * {1 - geometric mean over the rates of (inter mean / intra mean)} per laser count k (the
     frames' means of the model's bits per point, eval_final.json "val"), Delta = G32 - G64 (points);
  2. the same points (--same): the 64-laser pair's per-point bits (range + lateral, model.last_parts) restricted to the
     lasers that the 32-laser runs keep (laser % 2 == 0, LatticeFrames(laser_keep=2)), against the 32-laser pair on
     those points (all of theirs): G in % and the reduction in bits per point, per rate;
  3. the spread: Delta per contiguous block of the 408 frames (8 blocks of 51), the number of blocks with Delta > 0;
  4. report only (--same): per kind of point along its laser (smooth < 1% range change from the laser's previous return,
     slope 1-10%, step > 10%, first) and per class of ego speed (GT poses; stopped < 1 m/s, 1-8, > 8 m/s).

The reading (also fixed before): support = Delta >= +1.0 point, Delta > 0 in at least 6 of the 8 blocks and the same
direction on the same points; negative = Delta <= +0.3; in between otherwise (or opposite directions).

(2026-12-23, after the 2 x 2's result "in between") the 16-laser point, EXP-0285 (0251 + 0269's time edges): the same
tool with --keep 4 and the sparse pair in --intra32 / --inter32 (the "32" keys then mean the sparse side, 64 / keep
lasers; "keep" is written to the output); the 64-laser side restricted to laser % 4 == 0. Its reading, fixed before its
result in the EXP-0269-0274 doc: support = Delta >= +2.0 (the 32-laser +0.66 scaled with the spacing to 1.42 deg),
>= 6 of 8 blocks and the same direction on the same points; negative = Delta <= +1.0 (--support 2.0 --negative 1.0).

  python scripts/analysis/temporal_sparsity_2x2.py
  python scripts/analysis/temporal_sparsity_2x2.py --keep 4 --intra32 EXP-0251 --inter32 EXP-0285 --support 2.0 \
      --negative 1.0 --same --device cuda --out outputs/runs/ANA-HB209/sparsity_k4.json
  nice -n 19 env OMP_NUM_THREADS=4 python scripts/analysis/temporal_sparsity_2x2.py --same --stride 4 --device cuda \
      --out outputs/runs/ANA-HB209/sparsity_2x2.json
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
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

KINDS = ["smooth", "slope", "step", "first"]
SPEEDS = [("stopped", 0.0, 1.0), ("1-8 m/s", 1.0, 8.0), ("> 8 m/s", 8.0, 1e9)]


def gain(intra: dict, inter: dict) -> float:
    """G = 100 * (1 - geometric mean over the rates of the ratio of the means)."""
    r = [np.mean(inter[q]) / np.mean(intra[q]) for q in intra]
    return float(100 * (1 - np.exp(np.mean(np.log(r)))))


def per_frame(run: str) -> dict:
    d = json.loads((ROOT / "outputs/runs" / run / "eval_final.json").read_text())["val"]
    return {q: np.asarray(v["per_frame"]) for q, v in d.items()}


def kinds_of(p: np.ndarray, laser: np.ndarray) -> np.ndarray:
    """inter_gain_by_kind.py's classes: the relative range change from the laser's previous return."""
    r = np.linalg.norm(p, axis=1)
    prev_same = np.r_[False, laser[1:] == laser[:-1]]
    rel = np.full(len(p), np.inf)
    rel[1:] = np.abs(r[1:] - r[:-1]) / np.maximum(r[1:], 1e-9)
    return np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2)))


def speed_of(path: str) -> float:
    from pcc.lattice.data import rel_pose
    T = rel_pose(path)
    return float("nan") if T is None else float(np.linalg.norm(T[:3, 3]) / 0.1)


def same_points(a, files: list[str]) -> dict:
    """Per-point bits of the four runs on the kept lasers' points (64-laser runs restricted to laser % keep == 0)."""
    from inter_gain_by_kind import load_run, point_bits
    from pcc.lattice.data import collate
    from train_lattice import frames_for
    runs = {n: load_run(r, a.device) for n, r in
            (("intra64", a.intra64), ("inter64", a.inter64), ("intra32", a.intra32), ("inter32", a.inter32))}
    if a.smoke_keep:                         # smoke tests only: 64-laser stand-ins run on every 2nd laser
        runs = {n: (v[0], dict(v[1], laser_keep=a.keep), v[2]) if n.endswith("32") else v for n, v in runs.items()}
    ds = {n: frames_for(files, v[1]) for n, v in runs.items()}
    keep = {n: int(v[1].get("laser_keep", 1)) for n, v in runs.items()}
    assert keep["intra64"] == keep["inter64"] == 1, keep
    assert keep["intra32"] == keep["inter32"] == a.keep, keep
    acc = {f"{q:g}": {n: [] for n in runs} for q in a.posq}
    kinds, speeds = [], []
    with torch.no_grad():
        for i, f in enumerate(files):
            b = {n: collate([ds[n][i]]) for n in runs}
            sel = (b["intra64"]["laser"].numpy() % a.keep == 0) if keep["intra64"] == 1 else np.ones(len(b["intra64"]["p"]), bool)
            p32 = b["intra32"]["p"].numpy()
            # the same points in the same order: the 64-laser frame's kept lasers = the 32-laser frame
            assert np.array_equal(b["intra64"]["p"].numpy()[sel], p32), f"{f}: the kept points differ"
            assert torch.equal(b["intra64"]["p"], b["inter64"]["p"]) and torch.equal(b["intra32"]["p"], b["inter32"]["p"])
            kinds.append(kinds_of(p32, b["intra32"]["laser"].numpy()))
            speeds.append(np.full(len(p32), speed_of(f)))
            for q in a.posq:
                for n in runs:
                    bits = point_bits(*runs[n], b[n], q, a.device)
                    acc[f"{q:g}"][n].append(bits[sel] if n.endswith("64") else bits)
            print(f"{i + 1} / {len(files)} {Path(f).name}: {len(p32)} kept points, {speeds[-1][0]:.1f} m/s", flush=True)
    kind, speed = np.concatenate(kinds), np.concatenate(speeds)
    frames = np.concatenate([np.full(len(k), j) for j, k in enumerate(kinds)])
    res = {}
    for q, d in acc.items():
        x = {n: np.concatenate(v) for n, v in d.items()}
        fm = {n: np.array([v[frames == j].mean() for j in range(len(files))]) for n, v in x.items()}  # frame means
        row = dict(points=int(len(kind)))
        for k in ("64", "32"):
            row[f"intra{k}"], row[f"inter{k}"] = float(fm[f"intra{k}"].mean()), float(fm[f"inter{k}"].mean())
            row[f"cut{k}_bits"] = row[f"intra{k}"] - row[f"inter{k}"]
            row[f"cut{k}_pct"] = 100 * (1 - row[f"inter{k}"] / row[f"intra{k}"])
        row["kinds"] = {}
        for j, name in enumerate(KINDS):
            m = kind == j
            if m.any():
                row["kinds"][name] = dict(share=float(m.mean()), **{
                    f"cut{k}_pct": float(100 * (1 - x[f"inter{k}"][m].mean() / x[f"intra{k}"][m].mean())) for k in ("64", "32")})
        row["speeds"] = {}
        for name, lo, hi in SPEEDS:
            m = (speed >= lo) & (speed < hi)
            if m.any():
                row["speeds"][name] = dict(share=float(m.mean()), **{
                    f"cut{k}_pct": float(100 * (1 - x[f"inter{k}"][m].mean() / x[f"intra{k}"][m].mean())) for k in ("64", "32")})
        res[q] = row
    g = {k: float(100 * (1 - np.exp(np.mean([np.log(res[q][f"inter{k}"] / res[q][f"intra{k}"]) for q in res]))))
         for k in ("64", "32")}
    return dict(frames=len(files), rates=res, G64_same=g["64"], G32_same=g["32"], delta_same=g["32"] - g["64"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intra64", default="EXP-0238")
    ap.add_argument("--inter64", default="EXP-0274")
    ap.add_argument("--intra32", default="EXP-0250")
    ap.add_argument("--inter32", default="EXP-0269")
    ap.add_argument("--keep", type=int, default=2, help="the sparse pair's laser_keep (2: 32 lasers, 4: 16)")
    ap.add_argument("--support", type=float, default=1.0, help="the reading's support threshold on Delta (points)")
    ap.add_argument("--negative", type=float, default=0.3, help="the reading's negative threshold on Delta (points)")
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--same", action="store_true", help="step 2 (and 4): per-point bits on the kept lasers' points")
    ap.add_argument("--stride", type=int, default=1, help="--same: every n-th of the 408 dev frames")
    ap.add_argument("--limit", type=int, default=0, help="--same: the first N of those (a smoke test)")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 8.0, 16.0, 32.0, 64.0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke-keep", action="store_true",
                    help="smoke tests before the 32-laser runs exist: the 32-laser stand-ins read every 2nd laser")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = dict(runs=dict(intra64=a.intra64, inter64=a.inter64, intra32=a.intra32, inter32=a.inter32), keep=a.keep,
               thresholds=dict(support=a.support, negative=a.negative))
    if a.keep != 2:
        print(f"(the \"32\" labels below are the sparse pair: {64 // a.keep} lasers, laser_keep {a.keep})")
    try:
        pf = {n: per_frame(r) for n, r in out["runs"].items()}
    except FileNotFoundError as e:
        pf = None
        print(f"(step 1 skipped: {e})")
    if pf is not None:
        n = len(pf["intra64"]["4"])
        assert all(len(v[q]) == n for v in pf.values() for q in v), "the four runs' frames differ"
        g64, g32 = gain(pf["intra64"], pf["inter64"]), gain(pf["intra32"], pf["inter32"])
        print(f"1. all points ({n} frames): G64 = {g64:.2f}%, G32 = {g32:.2f}%, Delta = {g32 - g64:+.2f} points")
        for k in ("64", "32"):
            print(f"   {k} lasers: " + ", ".join(
                f"posQ {q} {pf['intra' + k][q].mean():.4f} -> {pf['inter' + k][q].mean():.4f} "
                f"({100 * (pf['inter' + k][q].mean() / pf['intra' + k][q].mean() - 1):+.2f}%, lower on "
                f"{(pf['inter' + k][q] < pf['intra' + k][q]).mean():.0%})" for q in pf["intra64"]))
        edges = np.linspace(0, n, a.blocks + 1).astype(int)
        blocks = []
        for s, e in zip(edges[:-1], edges[1:]):
            sl = lambda d: {q: v[s:e] for q, v in d.items()}                            # noqa: E731
            d64 = gain(sl(pf["intra64"]), sl(pf["inter64"]))
            d32 = gain(sl(pf["intra32"]), sl(pf["inter32"]))
            blocks.append(dict(frames=[int(s), int(e)], G64=d64, G32=d32, delta=d32 - d64))
        pos = sum(b["delta"] > 0 for b in blocks)
        print(f"3. blocks of ~{n // a.blocks} frames: Delta " + " ".join(f"{b['delta']:+.2f}" for b in blocks)
              + f"  ({pos} of {a.blocks} > 0)")
        out.update(frames=n, G64=g64, G32=g32, delta=g32 - g64, blocks=blocks, blocks_positive=int(pos))
    if a.same:
        from pcc.data import lidar
        files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 10)][:: a.stride]
        if a.limit:
            files = files[: a.limit]
        s = same_points(a, files)
        print(f"2. the same points ({s['frames']} frames, the kept lasers): G64 = {s['G64_same']:.2f}%, "
              f"G32 = {s['G32_same']:.2f}%, Delta = {s['delta_same']:+.2f} points")
        for q, r in s["rates"].items():
            print(f"   posQ {q}: 64 cut {r['cut64_bits']:.4f} bits/pt ({r['cut64_pct']:.2f}%), 32 cut "
                  f"{r['cut32_bits']:.4f} bits/pt ({r['cut32_pct']:.2f}%)")
            print("     kinds: " + "; ".join(f"{k} {v['share']:.0%}: {v['cut64_pct']:.1f} / {v['cut32_pct']:.1f}%"
                                         for k, v in r["kinds"].items()))
            print("     speeds: " + "; ".join(f"{k} {v['share']:.0%}: {v['cut64_pct']:.1f} / {v['cut32_pct']:.1f}%"
                                          for k, v in r["speeds"].items()))
        out["same"] = s
    if pf is not None:
        d = out["delta"]
        same_ok = None if "same" not in out else (np.sign(out["same"]["delta_same"]) == np.sign(d))
        if d >= a.support and out["blocks_positive"] >= 6 and same_ok is not False:
            verdict = "support" + ("" if same_ok else " (pending the same-point check)")
        elif d <= a.negative:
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
