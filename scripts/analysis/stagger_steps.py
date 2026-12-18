"""HB-179 (2026-12-19): sequential wavefront steps of brick-laid tiles (FrameState.set_sectors(S, stagger) after
set_bands, the codec's own scheduler: a covered target waits for the band above's chain with its sector index).

In the lock-step wavefront a band's bottom laser lags its top by (lasers - 1) x lead returns, so a stagger of
(lasers x lead) firings is the minimum; the lasers' return densities differ (dropouts), so a top laser can catch up
with the band above and wait - the steps grow unless the stagger has a margin. Schedule only, decoded azimuths from the
true voxels at posQ 16 (as tile_steps.py; the codec's own counts match it). Also the covered share of the returns of
bands 1.. (their top lasers read the band above there).

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/analysis/stagger_steps.py --n 10 --staggers 0 8 9 10 12 15
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.codec import OFF_MM, FrameState, quant_side  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402

ROWS = [1, 2, 3]
POSQ = 16.0


def simulate(b: dict, S: int, starts: list[int], lead: int, stagger: float) -> tuple[int, float, float]:
    p = b["p"].numpy()
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    counts = [len(ix) for ix in idx]
    th0 = np.array([b["th0"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    a = np.array([b["a"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    c = np.array([b["c"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    m = b["m"].numpy()[0]
    u_list = [b["u"].numpy()[ix].astype(np.int64) for ix in idx]
    st = FrameState(POSQ, counts, *quant_side(th0, a, c), m, u_list, lead=lead)
    vt = np.round((p * 1000.0 + OFF_MM) / POSQ).astype(np.int64)
    vt_flat = np.concatenate([vt[ix] for ix in idx])
    st.row_key = "decoded"
    st.set_bands(starts)
    st.set_sectors(S, stagger)
    top = np.isin(np.concatenate([np.full(n, k) for k, n in enumerate(counts)]), starts)
    cov_top = float(st.cov_flat[top].mean()) if st.stagger else 0.0
    N = int(st.n.sum())
    n_done, steps = 0, 0
    while n_done < N:
        targets = st.ready_targets(ROWS)
        assert targets, "deadlock"
        steps += 1
        tk = np.array([k for k, _ in targets], dtype=np.int64)
        ti = np.array([i for _, i in targets], dtype=np.int64)
        tg = st.off[tk] + ti
        st.vt_flat[tg] = vt_flat[tg]
        st.set_thd_flat(tg)
        st.done_flat[tg] = True
        st.note_decoded(tg)
        np.add.at(st.ptr, (tk, st.sec_flat[tg]), 1)
        n_done += len(targets)
    return steps, cov_top, float(top.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--sectors", type=int, default=8)
    ap.add_argument("--cuts", type=int, nargs="+", default=[8, 16, 24, 32, 40, 48, 56])
    ap.add_argument("--lead", type=int, default=6)
    ap.add_argument("--staggers", type=float, nargs="+", default=[0.0, 8.0, 9.0, 10.0, 12.0, 15.0])
    ap.add_argument("--out", default="outputs/runs/ANA-0024/stagger_steps.json")
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][: a.n]
    res = {f"{s:g}": dict(steps=[], cov_top=[]) for s in a.staggers}
    for i, f in enumerate(files):
        b = collate([LatticeFrames([f])[0]])
        line = []
        for sg in a.staggers:
            n, cov, _ = simulate(b, a.sectors, a.cuts, a.lead, sg)
            res[f"{sg:g}"]["steps"].append(n)
            res[f"{sg:g}"]["cov_top"].append(cov)
            line.append(f"{sg:g}: {n} ({cov:.2f})")
        print(f"[{i + 1}/{len(files)}] {Path(f).stem}  " + "  ".join(line), flush=True)
    print(f"\nmean steps (sectors {a.sectors}, band starts {a.cuts}, lead {a.lead}); covered share of the band tops")
    for k, v in res.items():
        print(f"  stagger {k:>4} deg: {np.mean(v['steps']):7.1f} steps (max {max(v['steps'])}), "
              f"covered {np.mean(v['cov_top']):.3f}")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
