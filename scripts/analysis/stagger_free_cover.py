"""HB-179 (2026-12-19): how many band-top returns could read the band above for free - without waiting for it.

The static brick-laid cover stalls the wavefront (stagger_steps.py). Here the codec's schedule runs without any
cross-band wait (the shifted tiles alone: the same steps as today), every return's decode step is recorded, and a return
of a band's top lasers (in-band index 0 / 1 / 2, whose rows 1..3 reach into the band above) counts as covered if the
band above's rows in its window - the six returns of each such row the context reads, ranks -3 .. +2 around its own
azimuth - were all decoded at an earlier step. This is the cover of an opportunistic rule (read the band above where it is already
decoded; both sides know the schedule), an upper bound for a rule computed from side information alone.

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/analysis/stagger_free_cover.py --n 3 --staggers 0 9 15 20 30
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


def run(b: dict, S: int, starts: list[int], lead: int, stagger: float):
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
    if st.stagger:
        st.cov_flat[:] = False                     # no cross-band waits: the schedule of the shifted tiles alone
    N = int(st.n.sum())
    step_of = np.full(N, -1, dtype=np.int64)
    n_done, steps = 0, 0
    while n_done < N:
        targets = st.ready_targets(ROWS)
        tk = np.array([k for k, _ in targets], dtype=np.int64)
        ti = np.array([i for _, i in targets], dtype=np.int64)
        tg = st.off[tk] + ti
        step_of[tg] = steps
        steps += 1
        st.vt_flat[tg] = vt_flat[tg]
        st.set_thd_flat(tg)
        st.done_flat[tg] = True
        st.note_decoded(tg)
        np.add.at(st.ptr, (tk, st.sec_flat[tg]), 1)
        n_done += len(targets)
    # cover: for returns of in-band index 0..2 of bands >= 1, the band-above rows within reach
    grp = st.grp
    first = {int(g): int(np.where(grp == g)[0][0]) for g in np.unique(grp)}
    thd = [st.thd_flat[st.off[k]:st.off[k] + st.n[k]] for k in range(K)]
    res = {}
    xcov = np.zeros(len(p), dtype=bool)                # per point of b (its order): the opportunistic cover
    for pos in (0, 1, 2):
        tot = cov = 0
        for k in range(K):
            g = int(grp[k])
            if g == 0 or k - first[g] != pos or st.n[k] == 0:
                continue
            ok = np.ones(int(st.n[k]), dtype=bool)
            any_row = False
            for o in ROWS:
                r = k - o
                if r < 0 or grp[r] != g - 1 or st.n[r] == 0:
                    continue
                any_row = True
                # the row's returns up to two past the target's azimuth (by decoded azimuth, sorted order of the row)
                ordr = np.argsort(thd[r], kind="stable")
                rank = np.searchsorted(thd[r][ordr], thd[k])                 # returns of row r below the target
                srt_step = step_of[st.off[r] + ordr]
                nr = int(st.n[r])
                # the slots the context reads: ranks rank - 3 .. rank + 2 of the row (those that exist)
                win = np.stack([srt_step[np.clip(rank + d, 0, nr - 1)] for d in range(-3, 3)], 1)
                ok &= win.max(1) < step_of[st.off[k]:st.off[k] + st.n[k]]
            if not any_row:
                continue
            tot += int(st.n[k])
            cov += int(ok.sum())
            xcov[idx[k]] = ok
        res[pos] = cov / max(tot, 1)
    run.xcov = xcov
    return steps, res


def cover_mask(b: dict, stagger: float, S: int = 8, starts=(8, 16, 24, 32, 40, 48, 56), lead: int = 6) -> np.ndarray:
    """The opportunistic cover of every point of b (bool, b's order) for build_context(..., stagger) via b["xcov"]."""
    run(b, S, list(starts), lead, stagger)
    return run.xcov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--sectors", type=int, default=8)
    ap.add_argument("--cuts", type=int, nargs="+", default=[8, 16, 24, 32, 40, 48, 56])
    ap.add_argument("--lead", type=int, default=6)
    ap.add_argument("--staggers", type=float, nargs="+", default=[0.0, 9.0, 15.0, 20.0, 30.0])
    ap.add_argument("--out", default="outputs/runs/ANA-0024/stagger_free_cover.json")
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][: a.n]
    out = {f"{s:g}": [] for s in a.staggers}
    for i, f in enumerate(files):
        b = collate([LatticeFrames([f])[0]])
        line = []
        for sg in a.staggers:
            steps, res = run(b, a.sectors, a.cuts, a.lead, sg)
            out[f"{sg:g}"].append(dict(steps=steps, cover=res))
            line.append(f"{sg:g}: {steps} steps, cover top/2nd/3rd {res[0]:.2f}/{res[1]:.2f}/{res[2]:.2f}")
        print(f"[{i + 1}/{len(files)}] {Path(f).stem}  " + " | ".join(line), flush=True)
    print("\nmean over frames:")
    for k, v in out.items():
        print(f"  stagger {k:>4} deg: {np.mean([x['steps'] for x in v]):6.1f} steps, cover "
              + " / ".join(f"{np.mean([x['cover'][p] for x in v]):.3f}" for p in (0, 1, 2)))
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
