"""First pass (2026-12-08, L11 visibility graph, bottom-up from "edges = 35% of the bits"): occlusion-bridging edges.

When a laser leaves a foreground object, its next return is usually on the background that the object hid. The lattice
coder's slots see the previous 8 firings of the same laser and windows of the lasers above. A bridging edge links the
exit point to the last background point before the occluder began (same laser), however long the occluder is.

Per exit event (range jumps up by > max(0.3 m, 5%) after a run that began with a jump down; nested runs use a stack):
  - bridge: range of the background point before the entry (top of the stack); bridge_any: best entry of the stack;
  - U: nearest-azimuth point of the laser above; U_win: best of the 13 nearest-azimuth points of the laser above
    (oracle choice within the window the model's row-1 slots see);
  - run length (firings), and whether the background point is still inside the previous-8 window.

  source env/activate.sh
  python scripts/analysis/occlusion_bridge_firstpass.py --frames 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.sensor import read_lattice  # noqa: E402


def tau(r):
    return max(0.3, 0.05 * r)


def frame(path: str) -> list[dict]:
    p, laser = read_lattice(path)
    r = np.linalg.norm(p, axis=1)
    az = np.arctan2(p[:, 1], p[:, 0])
    starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(p)]
    per_laser = {}
    for s, e in zip(starts, ends):
        o = np.argsort(az[s:e])
        per_laser[int(laser[s])] = (az[s:e][o], r[s:e][o])
    events = []
    for s, e in zip(starts, ends):
        L = int(laser[s])
        stack = []
        for t in range(s + 1, e):
            if r[t] < r[t - 1] - tau(r[t - 1]):
                stack.append((r[t - 1], t))
            elif r[t] > r[t - 1] + tau(r[t - 1]) and stack:
                bg_r, start = stack.pop()
                ev = dict(r=r[t], L1=r[t - 1], bridge=bg_r, bridge_any=min([bg_r] + [b for b, _ in stack],
                          key=lambda b: abs(b - r[t])), run=t - start)
                if L - 1 in per_laser:
                    a_up, r_up = per_laser[L - 1]
                    j = np.searchsorted(a_up, az[t])
                    idx = np.clip(np.arange(j - 6, j + 7), 0, len(a_up) - 1)
                    near = idx[np.argmin(np.abs(np.angle(np.exp(1j * (a_up[idx] - az[t])))))]
                    ev["U"] = r_up[near]
                    ev["U_win"] = r_up[idx][np.argmin(np.abs(r_up[idx] - r[t]))]
                events.append(ev)
    return events, len(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[:: args.stride][: args.frames]
    evs, n = [], 0
    for f in files:
        e, m = frame(str(f))
        evs += e
        n += m
    r = np.array([e["r"] for e in evs])
    err = {k: np.array([abs(e.get(k, np.inf) - e["r"]) for e in evs]) for k in ("L1", "bridge", "bridge_any", "U", "U_win")}
    run = np.array([e["run"] for e in evs])
    out = dict(exits_per_point=len(evs) / n, run_ge8=float((run >= 8).mean()), run_median=float(np.median(run)))
    for th in (0.05, 0.20):
        tag = f"{int(th * 100)}cm"
        for k, v in err.items():
            out[f"{k}_lt{tag}"] = float((v < th).mean())
        gain = (err["bridge_any"] < th) & (err["U_win"] >= th)
        out[f"bridge_good_U_win_bad_{tag}"] = float(gain.mean())
        out[f"bridge_good_U_win_bad_run_ge8_{tag}"] = float((gain & (run >= 8)).mean())
    out["exit_range_median"] = float(np.median(r))
    print(json.dumps({k: round(v, 4) for k, v in out.items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
