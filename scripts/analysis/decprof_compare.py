"""ANA-DECPROF3 against ANA-DECPROF2 (2026-12-22): decode times of the speed configurations alone on the GPU, before
(the window placement as a loop) and after the vectorised placement (codec.VEC_WINDOWS, byte-identical streams), on
the same frames and options; and the throughput of P decoding processes at once (DECPROF3's prof3_par/).

  python scripts/analysis/decprof_compare.py
"""
from __future__ import annotations

import json
import pstats
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "outputs/runs/ANA-0024"


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    out = {}
    for r in ["EXP-0258", "EXP-0260"]:
        rows = []
        for tag in [""] + [f"_{s}" for s in [11, 13, 15, 17, 19, 21]]:
            a = load(D / f"prof_decode_{r}{tag}.json")
            b = load(D / f"prof3_decode_{r}{tag}.json")
            if a is None or b is None:
                continue
            rows.append(dict(frame=b["frame"], steps=b["steps"], n=b["n"], lossless=b["lossless"],
                             bpp_same=abs(a["bpp"] - b["bpp"]) < 1e-12, dec2=a["decode_median_s"],
                             dec3=b["decode_median_s"], ms2=a["ms_per_step"], ms3=b["ms_per_step"]))
        loop = load(D / f"prof3_decode_{r}_loop.json")
        out[r] = dict(rows=rows, loop=loop)
        print(f"== {r} (posQ 16, GPU alone)")
        for x in rows:
            print(f"  {x['frame']}: {x['steps']} steps, decode {x['dec2']:.2f} -> {x['dec3']:.2f} s "
                  f"({x['dec3'] / x['dec2'] - 1:+.0%}), {x['ms2']:.1f} -> {x['ms3']:.1f} ms / step, lossless {x['lossless']}, "
                  f"same bytes {x['bpp_same']}")
        if loop is not None and rows:
            v = next((x for x in rows if x["frame"] == loop["frame"]), None)
            if v is not None:
                print(f"  same run, the loop (VEC_WINDOWS=0) on {loop['frame']}: {loop['decode_median_s']:.2f} s vs "
                      f"{v['dec3']:.2f} s vectorised ({v['dec3'] / loop['decode_median_s'] - 1:+.0%})")
        normal = [x["dec3"] for x in rows if x["steps"] < 520]
        if normal:
            print(f"  median of the frames with < 520 steps: {np.median(normal):.2f} s; all frames: "
                  f"{np.median([x['dec3'] for x in rows]):.2f} s (max {max(x['dec3'] for x in rows):.2f})")
        prof = D / f"prof3_decode_{r}.prof"
        if prof.exists():
            st = pstats.Stats(str(prof))
            tot = st.total_tt
            items = sorted(((v[3], k) for k, v in st.stats.items() if "pcc/lattice" in k[0]), reverse=True)[:12]
            print(f"  profile ({tot:.1f} s under cProfile), cumulative times of the codec's functions:")
            for ct, k in items:
                print(f"    {ct:6.2f} s ({ct / tot:4.0%})  {Path(k[0]).name}:{k[1]}({k[2]})")
    par = sorted((D / "prof3_par").glob("P*_08_*.json")) if (D / "prof3_par").exists() else []
    if par:
        by = {}
        for p in par:
            d = json.loads(p.read_text())
            P = int(p.name.split("_")[0][1:])
            by.setdefault(P, []).append(d)
        print("== throughput, 0258 posQ 16, 08 frames, P processes at once (GPU alone)")
        out["par"] = {}
        for P, ds in sorted(by.items()):
            med = [d["decode_median_s"] for d in ds]
            thr = sum(1.0 / m for m in med)
            ok = all(d["lossless"] for d in ds)
            out["par"][P] = dict(decode_median_s=med, frames_per_s=thr, lossless=ok)
            print(f"  P = {P}: decode per process {np.median(med):.1f} s (range {min(med):.1f}-{max(med):.1f}), "
                  f"throughput {thr:.3f} frames / s = {1.0 / thr:.1f} s per frame, all lossless {ok}")
    (D / "decprof3_compare.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
