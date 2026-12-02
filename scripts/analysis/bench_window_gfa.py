"""Stage 0 of ADR-0009: window GFA vs GFA-3D (C1g) - speed, memory and candidate quality, no training.

  A. per level, one module call (inference): graph / window build time and aggregation time
  B. whole model (ELiC + context modules), per frame: inference forward, and an AMP training step (fwd + bwd)
  C. candidate quality: exact 12-NN recall and adjacent-ring coverage of the window candidates vs the C1g pool

The GPU is shared with training jobs: variants are interleaved within every repetition and medians are reported;
compare ratios measured in the same run rather than absolute times. --mem-frac caps this process's GPU memory.

  python scripts/analysis/bench_window_gfa.py --out outputs/runs/ANA-0005
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.engine.evaluate import frame_bxyz  # noqa: E402
from pcc.graph.neighbors import build_candidates, spherical  # noqa: E402
from pcc.models.context import GFA3D, GFAWindow  # noqa: E402
from pcc.models.elic import ELiC, LevelInfo  # noqa: E402
from pcc.models.factory import build_model  # noqa: E402

FILES = [ROOT / f"third_party/ELiCv1/data/SemanticKITTIExample/sample_000{i}.ply" for i in (1, 2)]
POSQ = 4.0


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t), r


def frame_levels(f):
    bxyz = frame_bxyz(str(f), POSQ, False, "cuda")
    levels = ELiC.build_hierarchy(bxyz)
    B = 2 + len(levels)
    lvs = [LevelInfo(coords=x_C[:, 1:].contiguous(), bitdepth=2 + i, total_bitdepth=B, posq=POSQ)
           for i, (x_C, _) in enumerate(levels) if 2 + i >= 11]
    return bxyz, lvs


# ---------------------------------------------------------------------------------------------- A. modules
def bench_modules(frames, reps):
    mods = {
        "C1g (GFA-3D, dist_all, k=12)": GFA3D(32, select="dist_all", degree="uniform", k_mean=12),
        "W morton (all keys)": GFAWindow(32, order="morton"),
        "W scan (all keys)": GFAWindow(32, order="scan"),
        "W morton k=32": GFAWindow(32, order="morton", k_mean=32),
        "W morton k=32 feature1d": GFAWindow(32, order="morton", k_mean=32, degree="feature1d"),
        "W-rope morton (all keys)": GFAWindow(32, order="morton", geometry="rope"),
        "W-rope scan (all keys)": GFAWindow(32, order="scan", geometry="rope"),
        "W-rope morton k=32": GFAWindow(32, order="morton", k_mean=32, geometry="rope"),
        "W-rope morton k=32 feature1d": GFAWindow(32, order="morton", k_mean=32, degree="feature1d", geometry="rope"),
    }
    for m in mods.values():
        m.cuda().eval()
    rows = []
    for fi, (_, lvs) in enumerate(frames):
        for lv in lvs:
            N = lv.coords.shape[0]
            x = torch.randn(N, 32, device="cuda")
            acc = {k: dict(build=[], agg=[], mem=0) for k in mods}
            for r in range(reps + 1):                     # r = 0: warm-up
                for name, m in mods.items():
                    lv.cache.clear()
                    torch.cuda.empty_cache()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    with torch.no_grad():
                        if isinstance(m, GFA3D):
                            tb, (src, dst, indptr, sph) = timed(lambda: m.build_graph(x, lv))
                            tg, geo = timed(lambda: m._edge_geometry(lv.coords, src, dst, sph))
                            ta, _ = timed(lambda: m._aggregate(x, src, dst, indptr, geo, None))
                            tb += tg
                        else:
                            tb, lay = timed(lambda: m.layout(lv))
                            blk = m._block_rope if m.geometry == "rope" else m._block
                            ta, _ = timed(lambda: blk(x, lay, m.quota(x, lv, lay)))
                    if r > 0:
                        acc[name]["build"].append(tb)
                        acc[name]["agg"].append(ta)
                        acc[name]["mem"] = max(acc[name]["mem"], torch.cuda.max_memory_allocated() - base)
            for name, a in acc.items():
                rows.append(dict(frame=fi, bitdepth=lv.bitdepth, nodes=N, module=name,
                                 build_ms=statistics.median(a["build"]), agg_ms=statistics.median(a["agg"]),
                                 peak_mb=a["mem"] / 2 ** 20))
            print(f"[A] frame {fi} b{lv.bitdepth} N={N} done", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- B. whole model
def _gfa3d(**kw):
    return dict(name="gfa3d", select="dist_all", degree="uniform", k_mean=12, **kw)


def _win(order, **kw):
    return dict(name="gfa_window", order=order, **kw)


def _two(**kw):
    return [_win("morton", **kw), _win("scan", **kw)]


CONFIGS = {
    "A (ELiC)": None,
    "C1g (1 layer/site)": dict(min_bitdepth=11, sites=dict(s0=_gfa3d(), s1=_gfa3d())),
    "C1g x2 (2 layers/site)": dict(min_bitdepth=11, sites=dict(s0=[_gfa3d(), _gfa3d()], s1=[_gfa3d(), _gfa3d()])),
    "W morton (1 layer/site)": dict(min_bitdepth=11, sites=dict(s0=_win("morton"), s1=_win("morton"))),
    "W morton+scan (2 layers/site)": dict(min_bitdepth=11, sites=dict(s0=[_win("morton"), _win("scan")],
                                                                      s1=[_win("morton"), _win("scan")])),
    "W morton+scan k=32": dict(min_bitdepth=11, sites=dict(s0=[_win("morton", k_mean=32), _win("scan", k_mean=32)],
                                                           s1=[_win("morton", k_mean=32), _win("scan", k_mean=32)])),
    "W morton+scan k=32 feature1d": dict(min_bitdepth=11, sites=dict(
        s0=[_win("morton", k_mean=32, degree="feature1d"), _win("scan", k_mean=32, degree="feature1d")],
        s1=[_win("morton", k_mean=32, degree="feature1d"), _win("scan", k_mean=32, degree="feature1d")])),
    "W-rope morton (1 layer/site)": dict(min_bitdepth=11, sites=dict(s0=_win("morton", geometry="rope"),
                                                                     s1=_win("morton", geometry="rope"))),
    "W-rope morton+scan (2 layers/site)": dict(min_bitdepth=11, sites=dict(s0=_two(geometry="rope"),
                                                                           s1=_two(geometry="rope"))),
    "W-rope morton+scan k=32": dict(min_bitdepth=11, sites=dict(s0=_two(geometry="rope", k_mean=32),
                                                                s1=_two(geometry="rope", k_mean=32))),
    "W-rope morton+scan k=32 feature1d": dict(min_bitdepth=11, sites=dict(
        s0=_two(geometry="rope", k_mean=32, degree="feature1d"), s1=_two(geometry="rope", k_mean=32, degree="feature1d"))),
}


def bench_models(frames, reps_inf, reps_train):
    models = {}
    for name, ctx in CONFIGS.items():
        mcfg = dict(channels=32, kernel_size=3, K=5)
        if ctx is not None:
            mcfg["ctx"] = ctx
        torch.manual_seed(0)
        models[name] = build_model(mcfg).cuda()
    params = {n: sum(p.numel() for p in m.parameters()) for n, m in models.items()}
    inf = {n: [] for n in models}
    trn = {n: [] for n in models}
    mem = {n: 0 for n in models}
    oom = set()
    for r in range(reps_inf + 1):
        for bxyz, _ in frames:
            for name, m in models.items():
                m.eval()
                with torch.no_grad():
                    t, _ = timed(lambda: m(bxyz, posq=POSQ))
                if r > 0:
                    inf[name].append(t)
    for r in range(reps_train + 1):
        for bxyz, _ in frames:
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
                    t, _ = timed(step)
                except torch.cuda.OutOfMemoryError:
                    oom.add(name)
                    m.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    continue
                if r > 0:
                    trn[name].append(t)
                    mem[name] = max(mem[name], torch.cuda.max_memory_allocated() - base)
    rows = []
    a_inf = statistics.median(inf["A (ELiC)"])
    a_trn = statistics.median(trn["A (ELiC)"])
    for n in models:
        ti = statistics.median(inf[n])
        tt = statistics.median(trn[n]) if trn[n] else float("nan")
        rows.append(dict(config=n, params=params[n], infer_ms=ti, infer_x_elic=ti / a_inf, train_step_ms=tt,
                         train_x_elic=tt / a_trn, train_peak_mb=mem[n] / 2 ** 20 if trn[n] else float("nan"),
                         oom_at_cap=n in oom))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- C. candidates
def _adj(el_i, az_i, el_j, az_j):
    d_el = (el_j - el_i).abs() * 180 / math.pi
    d_az = (torch.remainder(az_j - az_i + math.pi, 2 * math.pi) - math.pi).abs() * 180 / math.pi
    return (d_el >= 0.2) & (d_el <= 1.0) & (d_az <= 0.5)


def candidate_quality(frames, P=64, span=32, k=12):
    rows = []
    for fi, (_, lvs) in enumerate(frames):
        for lv in lvs:
            coords, origin = lv.coords, lv.origin()
            N = coords.shape[0]
            _, az, el = spherical(coords, origin)
            nn_ = torch.from_numpy(cKDTree(coords.cpu().numpy()).query(coords.cpu().numpy(), k=k + 1)[1][:, 1:]).cuda()
            row = dict(frame=fi, bitdepth=lv.bitdepth, nodes=N)
            covered = {}
            for order in ("morton", "scan"):
                m = GFAWindow(32, order=order, window=P, span=span).cuda()
                lay = m.layout(lv)
                seq = torch.arange(N, device="cuda") if lay["perm"] is None else lay["perm"]
                pos = torch.empty_like(seq)
                pos[seq] = torch.arange(N, device="cuda")
                w = pos // P
                lo, hi = w * P - span, w * P + P + span           # key positions of the query's window
                pn = pos[nn_]
                covered[order] = (pn >= lo[:, None]) & (pn < hi[:, None])
                row[f"recall12_{order}"] = covered[order].float().mean().item()
                # adjacent-ring coverage of the window keys (excluding the query itself)
                adj = torch.zeros(N, dtype=torch.bool, device="cuda")
                ki = lay["k_idx"]
                for w0 in range(0, lay["Wn"], 256):
                    qi = lay["q_idx"][w0:w0 + 256]
                    kk = ki[w0:w0 + 256]
                    a = _adj(el[qi.clamp_min(0)][:, :, None], az[qi.clamp_min(0)][:, :, None],
                             el[kk.clamp_min(0)][:, None, :], az[kk.clamp_min(0)][:, None, :])
                    a = a & (kk >= 0)[:, None, :] & (kk[:, None, :] != qi[:, :, None])
                    hit = a.any(-1)
                    ok = qi >= 0
                    adj[qi[ok]] = hit[ok]
                row[f"adjring_{order}"] = adj.float().mean().item()
                covered[f"adj_{order}"] = adj
            row["recall12_union"] = (covered["morton"] | covered["scan"]).float().mean().item()
            row["adjring_union"] = (covered["adj_morton"] | covered["adj_scan"]).float().mean().item()
            c = build_candidates(coords, origin, k_local=16, morton_window=16, scan_window=8)
            cand = c["cand"]
            row["recall12_c1g_pool"] = (nn_[:, :, None] == cand[:, None, :]).any(-1).float().mean().item()
            a = _adj(el[:, None], az[:, None], el[cand.clamp_min(0)], az[cand.clamp_min(0)]) & (cand >= 0)
            row["adjring_c1g_pool"] = a.any(1).float().mean().item()
            row["c1g_pool_size"] = (cand >= 0).sum(1).float().mean().item()
            rows.append(row)
            print(f"[C] frame {fi} b{lv.bitdepth} done", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/runs/ANA-0005")
    ap.add_argument("--mem-frac", type=float, default=0.18, help="cap of this process's share of GPU memory")
    ap.add_argument("--reps-module", type=int, default=7)
    ap.add_argument("--reps-infer", type=int, default=7)
    ap.add_argument("--reps-train", type=int, default=4)
    ap.add_argument("--parts", default="CAB")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    frames = [frame_levels(f) for f in FILES]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    meta = dict(gpu=torch.cuda.get_device_name(), mem_frac=args.mem_frac, posq=POSQ, files=[f.name for f in FILES],
                note="GPU shared with training jobs; interleaved repetitions, medians")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    if "C" in args.parts:
        df = candidate_quality(frames)
        df.to_csv(out / "candidates.csv", index=False)
        print(df.drop(columns=["frame"]).groupby("bitdepth").mean().round(3).to_string(), flush=True)
    if "A" in args.parts:
        df = bench_modules(frames, args.reps_module)
        df.to_csv(out / "modules.csv", index=False)
        print(df.drop(columns=["frame"]).groupby(["bitdepth", "module"]).mean().round(2).to_string(), flush=True)
    if "B" in args.parts:
        df = bench_models(frames, args.reps_infer, args.reps_train)
        df.to_csv(out / "models.csv", index=False)
        print(df.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
