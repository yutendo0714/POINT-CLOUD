"""HB-206 first pass (2026-12-20): what the hybrid's steps pay where a row is cut (HB-200's border loss, ~20-28 bits
per interrupted row).

The real step coder (LAT3 or LAT2, the shorter) codes each row's returns' unit steps; a row of the lattice part that
stops at a sector border and starts again later carries one long step (the gap: the escape symbol, then the excess in
hexadecimal digits, ~20 bits), and LAT3's references (the odd-step events of the six lasers above, aligned per laser
pair) may lose their lock across the gap. Here, per frame and rate (HB-200's lambda-45 choices, dev):
  sub       the real coder on the lattice part (the shorter of LAT2 / LAT3, the C++ coders; rows re-based as the codec);
  decomp    the same coder on the whole frame's rows, the bits of the kept returns' steps (per-step code lengths of the
            Python LAT3 reference; the border-free share);
  jumps     the code length of the restarts' long steps inside sub (escape + digits);
  sub_free  sub with those long steps free (Python LAT3 with per-step lengths) - what remains is the references' and
            the contexts' disruption.

  python scripts/analysis/hb206_steps_border.py --every 4 --posq 32 64
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from laser_split_sectors import NB, OUT as OUT199, az_bin, files_for, out_tag  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import UNIT  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402

OUT = ROOT / "outputs/runs/ANA-HB205"


def uint_bits(v: int) -> float:
    """code_uint's length: (digits - 1) uniform in 16, then 4 bits per hexadecimal digit."""
    nd = max(1, math.ceil(math.log2(v + 1) / 4))
    return 4.0 + 4.0 * nd


def lat3_lengths(u_list, counts, a0, R: int = 6) -> list[np.ndarray]:
    """Per-step code lengths of codec.code_steps_xl_py (the same contexts and adaptation; step j of laser k at index j,
    0 for the first return)."""
    cnt_l = np.ones((16, 16, 16), dtype=np.int64)
    cnt_x = np.ones((23, 5, 16), dtype=np.int64)
    evs: list[np.ndarray] = []
    out = []
    for k, n_k in enumerate(counts):
        u = np.asarray(u_list[k], dtype=np.int64)
        L = np.zeros(n_k)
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
            n_j = int(u[j] - u[j - 1])
            s = min(n_j, 16) - 1
            L[j] = codec._sym_bits(c, s) + (uint_bits(n_j - 16) if s == 15 else 0.0)
            c[s] += 24
            if c.sum() > 60000:
                np.maximum(c // 2, 1, out=c)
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
        out.append(L)
    return out


def rows_of(b: dict, keep: np.ndarray):
    """Per laser: the kept returns' units re-based to the first kept one, and the start units (a0) from the quantised
    header start azimuth of the re-based row (as hybrid_codec: th0 + u0 x UNIT)."""
    laser = b["laser"].numpy()
    u = b["u"].numpy().astype(np.int64)
    th0 = b["th0"].numpy()
    K = int(laser.max()) + 1
    u_list, counts, th, idx = [], [], [], []
    for k in range(K):
        ix = np.where((laser == k) & keep)[0]
        idx.append(ix)
        if len(ix) == 0:
            u_list.append(np.zeros(0, np.int64))
            counts.append(0)
            th.append(0.0)
            continue
        u_list.append(u[ix] - u[ix[0]])
        counts.append(len(ix))
        th.append(float(th0[ix[0]] + u[ix[0]] * UNIT))
    a0 = codec.start_units(codec.quant_side(np.array(th), np.zeros(K), np.zeros(K))[0])
    return u_list, counts, list(a0), idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0254")
    ap.add_argument("--config", default="EXP-0254_lattice_dev_messages_h_off.yaml")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--dataset", default="dev", choices=["dev"])
    ap.add_argument("--tag", default="_lam45_fr300")
    ap.add_argument("--n-sec", type=int, default=16)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--posq", type=float, nargs="+", default=[32.0, 64.0])
    ap.add_argument("--gap", type=float, default=128.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import train_lattice as tl
    cfg = tl.load_config(str(ROOT / f"configs/lattice/{a.config}"))
    _, ctx_kw = tl.make_model(cfg["model"])
    choice = json.loads((OUT199 / f"sec_choice_{a.run}_{out_tag(a)}{a.tag}.json").read_text())
    files = [f for f in files_for(a.stride, a.dataset) if f in choice][:: a.every]
    if a.limit:
        files = files[: a.limit]
    ds = tl.frames_for(files, ctx_kw)
    rows = []
    t0 = time.time()
    for i, f in enumerate(files):
        b = collate([ds[i]])
        laser = b["laser"].numpy()
        p = b["p"].numpy()
        bins = az_bin(p[:, 0], p[:, 1])
        allk = np.ones(len(laser), bool)
        uf, cf, af, ixf = rows_of(b, allk)
        Lf = lat3_lengths(uf, cf, af)
        per_ret = np.zeros(len(laser))
        for k, ix in enumerate(ixf):
            if len(ix):
                per_ret[ix] = Lf[k]
        row = dict(file=f, n=int(len(laser)))
        for q in a.posq:
            qs = f"{q:g}"
            Ls = np.array(choice[f][f"{qs}_{a.n_sec}"]["Ls"])
            keep = laser < Ls[bins // (NB // a.n_sec)]
            if keep.all() or not keep.any():
                row[qs] = dict(skip=True)
                continue
            us, cs, as_, ixs = rows_of(b, keep)
            e2, e3 = codec.Enc(), codec.Enc()
            codec.code_steps(e2, us, cs)
            codec.code_steps_xl(e3, us, cs, as_)
            Ls3 = lat3_lengths(us, cs, as_)
            py3 = float(sum(x.sum() for x in Ls3))
            jumps = 0.0
            n_jump = 0
            jump_full = 0.0
            pos_full = {}
            for k, ix in enumerate(ixf):
                if len(ix):
                    pos_full[k] = np.searchsorted(ix, ixs[k])          # the kept returns' places in the whole row
            for k in range(len(us)):
                if cs[k] > 1:
                    # the hybrid's jumps: consecutive kept returns with returns of the whole row between them
                    J = np.where(np.diff(pos_full[k]) > 1)[0] + 1
                    jumps += float(Ls3[k][J].sum())
                    jump_full += float(per_ret[ixs[k][J]].sum())      # the same returns' steps in the whole frame
                    n_jump += len(J)
            # the border-free share: the whole frame's per-step lengths of the kept returns (the first kept return of
            # a row that starts mid-scan or after a gap carries the step into it - counted as in the whole frame)
            row[qs] = dict(sub=float(min(e2.bits["steps"], e3.bits["steps"])), lat2=float(e2.bits["steps"]),
                           lat3=float(e3.bits["steps"]), py3=py3, decomp=float(per_ret[keep].sum()),
                           jumps=jumps, n_jump=n_jump, jump_full=jump_full,
                           interruptions=int(np.abs(np.diff(np.r_[Ls, Ls[0]])).sum()))
        rows.append(row)
        print(f"  {i + 1} / {len(files)} {Path(f).stem} " + json.dumps(
            {qs: {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r_.items()}
             for qs, r_ in row.items() if isinstance(r_, dict)}) + f" ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"steps_border_{a.run}_e{a.every}.json").write_text(json.dumps(rows))
    for q in a.posq:
        qs = f"{q:g}"
        rr = [r[qs] for r in rows if not r[qs].get("skip")]
        n_i = sum(r["interruptions"] for r in rr)
        n_j = sum(r["n_jump"] for r in rr)
        loss = sum(r["sub"] - r["decomp"] for r in rr)
        print(f"posQ {qs}: {len(rr)} frames; border loss of the steps {loss / max(n_i, 1):.1f} bit / interruption "
              f"({loss / len(rr):.0f} / frame); Python LAT3 vs C++ LAT3 {sum(r['py3'] - r['lat3'] for r in rr) / len(rr):+.1f} / frame; "
              f"hybrid jumps {n_j / len(rr):.1f} / frame at {sum(r['jumps'] for r in rr) / max(n_j, 1):.1f} bit each "
              f"(whole frame {sum(r['jump_full'] for r in rr) / max(n_j, 1):.1f}; the excess "
              f"{sum(r['jumps'] - r['jump_full'] for r in rr) / max(loss, 1e-9) * 100:.0f}% of the loss); LAT3 chosen "
              f"{np.mean([r['lat3'] <= r['lat2'] for r in rr]) * 100:.0f}%")


if __name__ == "__main__":
    main()
