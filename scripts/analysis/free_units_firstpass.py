"""HB-177 first pass (2026-12-19): the encoder chooses the returns' 0.09-deg units (the acquisition graph's node
positions along the azimuth); the decoder is unchanged.

The step classes (side information, ~0.31-0.43 bpp on KITTI dev frames, 10-13% of the bits at posQ 64) give each
return's unit u_j; the ray of the return is aimed from u_j (the Kalman filter corrects a slowly varying offset). Today
u is the running sum of rounded azimuth differences (data.frame_inputs), and most of the step bits are the beat (1 vs 2
units, HB-138 / HB-172), which is the jitter of the firing times: random, unpredictable. The decoder needs only the
voxel set, so any increasing unit sequence is a valid stream: where the true azimuth sits near a half-unit, either
rounding aims the ray almost equally well (0.5 + delta units off instead of <= 0.5), and the encoder can pick the one
the step coder expects. Here, without the geometry (no model), per variant:
  - the LAT3 step bits per point (the codec's coder, exact 16-bit CDF code lengths, adaptive counts as in the codec);
  - the aiming error against the true azimuth, e = u' - u~ (u~ = (unwrapped azimuth - first) / UNIT), raw and
    high-passed (minus the running median over +-16 returns: the part the Kalman offset cannot follow), in units and
    in mm at the return's range.
Variants: true (u as today); round (u' = round(u~), increasing); free:delta (greedy: per return the cheapest symbol
under the coder's current counts among the units within 0.5 + delta of u~, ties to the nearest); free_q:posQ (delta per
return from the range: the extra error at most beta * posQ, beta = 0.25).

  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/free_units_firstpass.py --n 10
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import UNIT  # noqa: E402
from pcc.lattice.data import LatticeFrames  # noqa: E402
from pcc.lattice.sensor import read_lattice, tproxy, undo_motion  # noqa: E402


def sym_bits(c: np.ndarray, s: int) -> float:
    """Code length of symbol s under the codec's 16-bit CDF from counts c (codec.cdf_from_counts)."""
    cum = np.concatenate([[0], np.cumsum(c)]).astype(np.int64)
    cdf = (cum * (65536 - 16)) // int(cum[-1]) + np.arange(17)
    cdf[16] = 65536
    return 16.0 - math.log2(int(cdf[s + 1] - cdf[s]))


def esc_bits(v: int) -> float:
    """code_uint: (number of hex digits - 1) then the digits, all uniform 16-ary."""
    nd = max(1, math.ceil(math.log2(v + 1) / 4))
    return 4.0 * (1 + nd)


def lat3(ut_list, counts, a0, choose=None, R: int = 6):
    """codec.code_steps_xl_py with a chooser: choose(k, j, u_prev) -> candidate units (None: the true u). Returns the
    chosen u per laser and the bits."""
    cnt_l = np.ones((16, 16, 16), dtype=np.int64)
    cnt_x = np.ones((23, 5, 16), dtype=np.int64)
    evs: list[np.ndarray] = []
    out, bits = [], 0.0
    for k, n_k in enumerate(counts):
        u = np.zeros(n_k, dtype=np.int64)
        refs = [codec._Aligner(evs[k - r]) for r in range(1, R + 1) if k - r >= 0 and len(evs[k - r]) > 3]
        A: list[int] = []
        since, period, pos, last_odd = 0, 0, 0, None
        for j in range(1, n_k):
            here = a0[k] + int(u[j - 1])
            best, bkey = None, None
            for al in refs:
                if al.pred is not None:
                    key = (sum(al.hits[-8:]), al.conf())
                    if bkey is None or key > bkey:
                        best, bkey = al, key
            if best is not None and best.conf() >= 2:
                c = cnt_x[int(np.clip(best.pred - here, -2, 20)) + 2, best.conf()]
            else:
                c = cnt_l[min(since, 15), period]
            global CROSS
            CROSS = best is not None and best.conf() >= 2
            cands = None if choose is None else choose(k, j, int(u[j - 1]))
            if cands is None:
                n_j = int(ut_list[k][j] - ut_list[k][j - 1])
            else:
                best_n, best_key = None, None
                for v, err in cands:
                    n = v - int(u[j - 1])
                    s = min(n, 16) - 1
                    b = sym_bits(c, s) + (esc_bits(n - 16) if n >= 16 else 0.0)
                    key = (round(b, 9), err)
                    if best_key is None or key < best_key:
                        best_n, best_key = n, key
                n_j = best_n
            s = min(n_j, 16) - 1
            bits += sym_bits(c, s) + (esc_bits(n_j - 16) if n_j >= 16 else 0.0)
            c[s] += 24
            if c.sum() > 60000:
                np.maximum(c // 2, 1, out=c)
            u[j] = u[j - 1] + n_j
            pos += n_j
            if n_j % 2 == 1:
                if last_odd is not None:
                    period = min(pos - last_odd, 15)
                last_odd, since = pos, 0
                A.append(a0[k] + (int(u[j]) if n_j == 1 else int(u[j - 1]) + 1))
                for al in refs:
                    al.update(A)
            else:
                since += n_j
        evs.append(np.asarray(A, dtype=np.int64))
        out.append(u)
    return out, bits


def make_chooser(ucont, slack):
    """Candidates within 0.5 + slack[k][j] units of the continuous position (increasing); never empty."""
    def choose(k, j, u_prev):
        x = float(ucont[k][j])
        d = 0.5 + float(slack[k][j])
        lo, hi = math.ceil(x - d - 1e-9), math.floor(x + d + 1e-9)
        cands = [(v, abs(v - x)) for v in range(max(lo, u_prev + 1), hi + 1)]
        if not cands:
            v = max(u_prev + 1, int(round(x)))
            cands = [(v, abs(v - x))]
        return cands
    return choose


CROSS = False


def make_relx_chooser(ut, allow):
    """As make_rel_chooser, but only where the cross-laser (LAT3) predictor is active (CROSS): the choice can only
    move this laser's events onto the ones predicted from the lasers above."""
    inner = make_rel_chooser(ut, allow)

    def choose(k, j, u_prev):
        if not CROSS:
            t = int(ut[k][j])
            v = max(u_prev + 1, t)
            return [(v, abs(v - t))]
        return inner(k, j, u_prev)
    return choose


def make_rel_chooser(ut, allow):
    """Candidates within +-1 of the true unit where allow[k][j] (else the true unit), increasing; never empty. err =
    distance to the true unit (ties keep it)."""
    def choose(k, j, u_prev):
        t = int(ut[k][j])
        vs = [t - 1, t, t + 1] if allow[k][j] else [t]
        cands = [(v, abs(v - t)) for v in vs if v > u_prev]
        if not cands:
            v = max(u_prev + 1, t)
            cands = [(v, abs(v - t))]
        return cands
    return choose


def running_median(e: np.ndarray, h: int = 16) -> np.ndarray:
    n = len(e)
    out = np.empty(n)
    for i in range(n):
        out[i] = np.median(e[max(0, i - h):min(n, i + h + 1)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--deltas", type=float, nargs="*", default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--posqs", type=float, nargs="*", default=[4.0, 16.0, 64.0])
    ap.add_argument("--beta", type=float, default=0.25)
    ap.add_argument("--rel", type=float, nargs="*", default=[],
                    help="rel variants: 0 = +-1 of the true unit everywhere; posQ = only where range * UNIT <= posQ / 2")
    ap.add_argument("--only-rel", action="store_true")
    ap.add_argument("--relx", type=float, nargs="*", default=[])
    ap.add_argument("--out", default="outputs/runs/ANA-0024/free_units_firstpass.json")
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][: a.n]
    variants = ["true", "round"] + [f"free:{d:g}" for d in a.deltas] + [f"free_q:{q:g}" for q in a.posqs]
    if a.only_rel:
        variants = ["true"]
    variants += [f"rel:{q:g}" for q in a.rel] + [f"relx:{q:g}" for q in a.relx]
    acc = {v: dict(bits=0.0, e2=0.0, ehp2=0.0, mm_hp=[], changed=0) for v in variants}
    N = 0
    t0 = time.time()
    for i, fpath in enumerate(files):
        ds = LatticeFrames([fpath])
        d = ds[0]
        m, _, _ = ds.sensor(fpath)
        laser, u = d["laser"].numpy(), d["u"].numpy().astype(np.int64)
        th0 = d["th0"].numpy()
        xyz, _ = read_lattice(fpath)
        q = undo_motion(m, xyz, tproxy(np.arctan2(xyz[:, 1], xyz[:, 0])))
        th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
        r = np.linalg.norm(xyz, axis=1)
        K = int(laser.max()) + 1
        idx = [np.where(laser == k)[0] for k in range(K)]
        counts = [len(ix) for ix in idx]
        ut = [u[ix] for ix in idx]
        uc = []
        for ix in idx:
            tk = np.unwrap(th[ix]) if len(ix) else np.zeros(0)
            uc.append((tk - tk[0]) / UNIT if len(ix) else tk)
        rr = [r[ix] for ix in idx]
        th0k = np.array([th0[ix[0]] if len(ix) else 0.0 for ix in idx])
        a0 = codec.start_units(codec.quant_side(th0k, np.zeros(K), np.zeros(K))[0])
        rnd = [np.maximum.accumulate(np.round(x).astype(np.int64) - np.arange(len(x))) + np.arange(len(x)) for x in uc]
        for v in variants:
            if v == "true":
                ul, b = lat3(ut, counts, a0)
            elif v == "round":
                ul, b = lat3(rnd, counts, a0)
            elif v.startswith("free:"):
                dl = float(v.split(":")[1])
                ul, b = lat3(None, counts, a0, make_chooser(uc, [np.full(n, dl) for n in counts]))
            elif v.startswith("rel:") or v.startswith("relx:"):
                pq = float(v.split(":")[1])
                al = [np.ones(len(x), bool) if pq == 0 else x * 1000.0 * UNIT <= pq / 2 for x in rr]
                mk = make_rel_chooser if v.startswith("rel:") else make_relx_chooser
                ul, b = lat3(None, counts, a0, mk(ut, al))
            else:
                pq = float(v.split(":")[1])
                sl = [np.clip(a.beta * pq / (np.maximum(x, 0.5) * 1000.0 * UNIT), 0.0, 0.5) for x in rr]
                ul, b = lat3(None, counts, a0, make_chooser(uc, sl))
            A = acc[v]
            A["bits"] += b
            for k in range(K):
                if counts[k] < 2:
                    continue
                e = ul[k] - uc[k]
                hp = e - running_median(e)
                A["e2"] += float((e ** 2).sum())
                A["ehp2"] += float((hp ** 2).sum())
                A["mm_hp"].append(np.abs(hp) * rr[k] * UNIT * 1000.0)
                A["changed"] += int((ul[k] != rnd[k]).sum())
        N += len(u)
        print(f"[{i + 1}/{len(files)}] {Path(fpath).stem} {time.time() - t0:.0f} s: " + ", ".join(
            f"{v} {acc[v]['bits'] / N:.4f}" for v in variants), flush=True)
    res = {"n_points": N, "frames": [Path(f).stem for f in files], "variants": {}}
    print(f"\n{len(files)} frames of 08 (every {a.stride}), {N} points")
    print(f"{'variant':>12} {'bits/pt':>8} {'rms e':>7} {'rms hp':>7} {'hp mm p50/p90/p99':>20} {'changed':>8}")
    for v in variants:
        A = acc[v]
        mm = np.concatenate(A["mm_hp"])
        row = dict(bits_per_point=A["bits"] / N, rms_e=math.sqrt(A["e2"] / N), rms_hp=math.sqrt(A["ehp2"] / N),
                   hp_mm_p50=float(np.percentile(mm, 50)), hp_mm_p90=float(np.percentile(mm, 90)),
                   hp_mm_p99=float(np.percentile(mm, 99)), changed_vs_round=A["changed"] / N)
        res["variants"][v] = row
        print(f"{v:>12} {row['bits_per_point']:8.4f} {row['rms_e']:7.3f} {row['rms_hp']:7.3f} "
              f"{row['hp_mm_p50']:6.1f}/{row['hp_mm_p90']:6.1f}/{row['hp_mm_p99']:6.1f} {row['changed_vs_round']:8.3f}")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
