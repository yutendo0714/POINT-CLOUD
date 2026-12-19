"""HB-191 pre-check (2026-12-19, geometry only, no model): could the encoder fill a gap (a missed firing: a step of
>= 3 units between two returns of one laser) with a virtual return that lands in a voxel already in the set (the
decoded voxel set unchanged, the decoder unchanged; the reverse of HB-140's contraction)? The virtual ray is the
direction interpolated between the gap's two returns at the missed firing's fraction; the virtual point is placed at
the previous / next / interpolated range, lateral correction 0. Counts the fillable single-firing gaps (3-4 units) and
2-8 firing gaps per posQ, by the gap's mean range. KITTI 08, every 400th scan from 400 (10 scans, as HB-178).

  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/gap_fill_precheck.py
"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar
from pcc.lattice.data import LatticeFrames
from pcc.lattice.context import OFF_MM

P0 = 1.845
files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 400)]
files = [f for f in files if int(Path(f).stem) > 0][:10]
Q = [8.0, 16.0, 32.0, 64.0]
stats = {q: dict(single=0, single_fill=0, single_fill_pn=0, multi=0, multi_fill=0) for q in Q}
by_range = {q: np.zeros((6, 2), dtype=np.int64) for q in Q}
redges = np.array([5, 10, 20, 30, 50])
n_steps = n_single = n_multi = n_long = 0
for fpath in files:
    d = LatticeFrames([fpath])[0]
    p = d["p"].numpy(); laser = d["laser"].numpy(); u = d["u"].numpy().astype(np.int64)
    K = int(laser.max()) + 1
    for q in Q:
        V = np.round((p * 1000.0 + OFF_MM) / q).astype(np.int64)
        key = lambda v: (v[:, 0] * 1_000_003 + v[:, 1]) * 1_000_033 + v[:, 2]
        S = set(key(V).tolist())
        stats[q]["_S"] = S
        stats[q]["_V"] = V
    for k in range(K):
        ix = np.where(laser == k)[0]
        if len(ix) < 2:
            continue
        n = np.diff(u[ix])
        n_steps += len(n)
        g = np.where(n >= 3)[0]
        for j in g:
            i0, i1 = ix[j], ix[j + 1]
            nf = int(round(n[j] / P0))          # firings spanned
            if n[j] >= 16:
                n_long += 1
                continue
            miss = nf - 1
            if miss < 1:
                continue
            if miss == 1: n_single += 1
            else: n_multi += 1
            a0_, a1_ = p[i0], p[i1]
            r0, r1 = np.linalg.norm(a0_), np.linalg.norm(a1_)
            d0, d1 = a0_ / r0, a1_ / r1
            for q in Q:
                S, V = stats[q]["_S"], stats[q]["_V"]
                ok_all = True; ok_pn_all = True
                for m in range(1, miss + 1):
                    t = m / nf
                    dv = (1 - t) * d0 + t * d1; dv /= np.linalg.norm(dv)
                    ok = ok_pn = False
                    for r in (r0, r1, (1 - t) * r0 + t * r1):
                        v = np.round((dv * r * 1000.0 + OFF_MM) / q).astype(np.int64)[None]
                        kv = int(((v[:, 0] * 1_000_003 + v[:, 1]) * 1_000_033 + v[:, 2])[0])
                        if kv in S:
                            ok = True
                            if (v[0] == V[i0]).all() or (v[0] == V[i1]).all():
                                ok_pn = True
                    ok_all &= ok; ok_pn_all &= ok_pn
                if miss == 1:
                    stats[q]["single"] += 1; stats[q]["single_fill"] += ok_all; stats[q]["single_fill_pn"] += ok_pn_all
                    rb = int(np.searchsorted(redges, 0.5 * (r0 + r1)))
                    by_range[q][rb, 0] += 1; by_range[q][rb, 1] += ok_all
                else:
                    stats[q]["multi"] += 1; stats[q]["multi_fill"] += ok_all
    print(Path(fpath).stem, flush=True)
print(f"steps {n_steps}, single-firing gaps {n_single}, 2-8 firings {n_multi}, long (>=16 units) {n_long}")
for q in Q:
    s = stats[q]
    print(f"posQ {q:g}: single fillable {s['single_fill']}/{s['single']} = {s['single_fill']/max(1,s['single']):.1%} "
          f"(prev/next voxel {s['single_fill_pn']/max(1,s['single']):.1%}); multi {s['multi_fill']}/{s['multi']} = "
          f"{s['multi_fill']/max(1,s['multi']):.1%}")
    print("   by mean range <5,<10,<20,<30,<50,>=50 m: " + ", ".join(
        f"{a}/{b0} ({a/max(1,b0):.0%})" for b0, a in by_range[q]))
