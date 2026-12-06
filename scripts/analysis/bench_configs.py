"""Speed and memory of whole models built from experiment configs (inference forward and one AMP training step).

Same protocol as bench_window_gfa.py part B (ANA-0005): two KITTI sample frames at posQ 4 (16 bit), variants
interleaved within every repetition, medians, ratios to the first config. The weights are untrained (timing does
not depend on them). On a GPU shared with training jobs the absolute times are inflated: compare the ratios.

  python scripts/analysis/bench_configs.py EXP-0002 EXP-0048 EXP-0116 EXP-0106 EXP-0107 EXP-0123 --mem-frac 0.3
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from train import load_config  # noqa: E402
from pcc.engine.evaluate import frame_bxyz  # noqa: E402
from pcc.models.factory import build_model  # noqa: E402

FILES = [ROOT / f"third_party/ELiCv1/data/SemanticKITTIExample/sample_000{i}.ply" for i in (1, 2)]
POSQ = 4.0


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--reps-inf", type=int, default=10)
    ap.add_argument("--reps-train", type=int, default=5)
    ap.add_argument("--mem-frac", type=float, default=None)
    args = ap.parse_args()
    if args.mem_frac:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    frames = [frame_bxyz(str(f), POSQ, False, "cuda") for f in FILES]
    models, params = {}, {}
    for run in args.runs:
        cfg = load_config(str(next((ROOT / "configs/experiments").glob(f"{run}_*.yaml"))))
        torch.manual_seed(0)
        models[run] = build_model(cfg["model"]).cuda()
        params[run] = sum(p.numel() for p in models[run].parameters())
    inf = {n: [] for n in models}
    trn = {n: [] for n in models}
    mem = {n: 0 for n in models}
    oom = set()
    for r in range(args.reps_inf + 1):                       # r = 0: warm-up
        for bxyz in frames:
            for name, m in models.items():
                m.eval()
                with torch.no_grad():
                    t = timed(lambda: m(bxyz, posq=POSQ))
                if r > 0:
                    inf[name].append(t)
    for r in range(args.reps_train + 1):
        for bxyz in frames:
            for name, m in models.items():
                if name in oom:
                    continue
                m.train()
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()

                def step():
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = m(bxyz, posq=POSQ)["bpp"]
                    loss.backward()
                    m.zero_grad(set_to_none=True)

                try:
                    t = timed(step)
                except torch.cuda.OutOfMemoryError:
                    oom.add(name)
                    m.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    continue
                if r > 0:
                    trn[name].append(t)
                    mem[name] = max(mem[name], torch.cuda.max_memory_allocated() - base)
    ref = args.runs[0]
    a_inf, a_trn = statistics.median(inf[ref]), statistics.median(trn[ref])
    print(f"| run | params | inference [ms] | x {ref} | train step [ms] | x {ref} | train peak [MB] |")
    print("|---|---|---|---|---|---|---|")
    for n in models:
        ti = statistics.median(inf[n])
        tt = statistics.median(trn[n]) if trn[n] else float("nan")
        print(f"| {n} | {params[n]} | {ti:.0f} | {ti / a_inf:.2f} | {tt:.0f} | {tt / a_trn:.2f} | "
              f"{mem[n] / 2 ** 20:.0f}{' (OOM)' if n in oom else ''} |")


if __name__ == "__main__":
    main()
