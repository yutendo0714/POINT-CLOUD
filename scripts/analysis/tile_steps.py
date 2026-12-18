"""Sequential steps of the lattice wavefront when the acquisition graph is cut into tiles (ANA-0022 section 5, the
strategy feedback of 2026-12-14: redesign the dependencies along the lasers as well as along the azimuth).

A tile = (azimuth sector, laser group). Sectors (HB-151) cut the scan into S wedges of nominal azimuth; laser groups
cut the 64 lasers into G bands of consecutive lasers, and a laser does not wait for (nor see) a row above in another
band - the band's top laser starts at once, like the frame's top laser. All tiles advance in parallel; within a tile
the schedule is the codec's (FrameState.ready_targets: a laser waits until the rows above are decoded `lead` returns
past its predicted index). The decoded azimuths come from the true voxels at posQ 16, as the codec's
(set_thd_flat).

Cuts: uniform bands (--groups G) or explicit band starts (--cuts 16 32 48). The steps of the codec itself are
reported by encode (stats["steps"]); this script only simulates the schedule (no model, a second per frame).

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/analysis/tile_steps.py --seq 08 --n 20 --sectors 1 8 16 --groups 1 2 4 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.codec import OFF_MM, FrameState, quant_side  # noqa: E402
from pcc.lattice.data import LatticeFrames  # noqa: E402

ROWS = [1, 2, 3]          # the rows above of the current models (0192: rows 1 / 2 / 3)
POSQ = 16.0               # the decoded voxels' size (the step counts of the codec were measured at posQ 16)


class TileState(FrameState):
    """FrameState whose rows above in another laser band are not waited for (and not seen)."""

    grp = None

    def set_bands(self, starts: list[int]):
        g = np.zeros(self.K, dtype=np.int64)
        for s in sorted(starts):
            if 0 < s < self.K:
                g[s:] += 1
        self.grp = g

    def windows(self, tk, est, o, ti=None):
        valid, r, lo, hi = super().windows(tk, est, o, ti)
        if self.grp is not None:
            valid = valid & (self.grp[np.where(valid, r, tk)] == self.grp[tk])
        return valid, r, lo, hi


def frame_state(b: dict, lead: int) -> tuple[TileState, list[np.ndarray]]:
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
    st = TileState(POSQ, counts, *quant_side(th0, a, c), m, u_list, lead=lead)
    # decoded voxels: the true ones (the codec's decoded azimuth comes from the decoded voxel centre, set_thd_flat)
    vt = np.round((p * 1000.0 + OFF_MM) / POSQ).astype(np.int64)
    vt_flat = np.concatenate([vt[ix] for ix in idx]) if len(p) else np.zeros((0, 3), dtype=np.int64)
    return st, vt_flat


def simulate(b: dict, S: int, starts: list[int], lead: int, row_key: str = "nominal") -> int:
    st, vt_flat = frame_state(b, lead)
    st.row_key = row_key                       # HB-170: the rows-above windows by decoded azimuths
    if S > 1:
        st.set_sectors(S)
    if starts:
        st.set_bands(starts)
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
        if S > 1:
            np.add.at(st.ptr, (tk, st.sec_flat[tg]), 1)
        else:
            np.add.at(st.dec, tk, 1)
        n_done += len(targets)
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08", help="SemanticKITTI sequence (08 = the dev split)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--sectors", type=int, nargs="+", default=[1, 8, 16])
    ap.add_argument("--groups", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--cuts", type=int, nargs="*", default=None, help="explicit band starts (one extra layout)")
    ap.add_argument("--lead", type=int, default=6)
    ap.add_argument("--row-key", default="nominal", choices=["nominal", "decoded"],
                    help="HB-170: the rows-above windows among the nominal or the decoded azimuths")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = lidar.semantickitti_files(ROOT / "data/semantickitti", [args.seq], 1)
    files = files[:: max(1, len(files) // args.n)][: args.n]
    ds = LatticeFrames(files, temporal=False)
    layouts = {f"G{G}": [round(64 * j / G) for j in range(1, G)] for G in args.groups}
    if args.cuts:
        layouts["cuts_" + "_".join(map(str, args.cuts))] = list(args.cuts)
    res: dict[str, list[int]] = {}
    for i in range(len(ds)):
        from pcc.lattice.data import collate
        b = collate([ds[i]])
        line = []
        for S in args.sectors:
            for name, starts in layouts.items():
                n = simulate(b, S, starts, args.lead, args.row_key)
                res.setdefault(f"S{S}_{name}", []).append(n)
                line.append(f"S{S}/{name} {n}")
        print(f"[{i + 1}/{len(ds)}] {Path(files[i]).parent.parent.name}/{Path(files[i]).stem}: " + "  ".join(line), flush=True)
    print("mean steps per frame (lead %d, row keys %s):" % (args.lead, args.row_key))
    for k, v in res.items():
        print(f"  {k:16s} {np.mean(v):8.1f}  (min {min(v)}, max {max(v)})")
    if args.out:
        Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(ROOT / args.out).write_text(json.dumps({k: dict(mean=float(np.mean(v)), steps=v) for k, v in res.items()},
                                                    indent=1))


if __name__ == "__main__":
    main()
