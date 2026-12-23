"""Per-point bits of two lattice runs on the same frames, broken down by groups of points (analysis only).

HB-214 (2026-12-23): where does the change between two lattice models come from - first use, EXP-0282 (trunk width
1024) against its pair EXP-0254 (512, the same seed, data order and budget)? `dump` writes, for one run, the model's
range and lateral bits per point (model.last_parts, as class_bits.py) on dev frames of 08 together with the point's
groups; `compare` reads two dumps of the same frames and gives, per group, the share of the points, of the reference's
bits and of the total change (the change's share over the bits' share says where the change is concentrated).

Groups (diagnostic - the class and the kind use the true values, they are not decodable as such):
  sem    the SemanticKITTI class (as class_bits.py; moving classes 252-259 apart)
  kind   along the point's laser: smooth / slope / step (relative range change from the laser's previous return
         < 1% / < 10% / more), head (no previous return of the laser in the frame)
  dist   range < 10 / 10-20 / 20-40 / >= 40 m
  laser  the laser's row 0-15 (top) / 16-31 / 32-47 / 48-63 (bottom)
  hard   the reference's bits of the point, in deciles of the reference (per posQ). Selecting on the reference's
         own bits favours the new model in the top deciles (regression to the mean) - hard_sym below does not
  hard_sym  deciles of the mean of the two models' bits (symmetric)
Decodable groups (2026-12-23 14h, the reading's question 'can a decoder tell these points apart'; per posQ, from
the reference's context, used for both runs):
  msg0   the argmax of the message (HB-181) of the laser's previous return: which edge kind explained it
  agree  min |log-depth difference| between the laser's previous return and the returns of the row above
  chain  median |second difference| of the log depths along the laser's previous returns (roughness)

  python scripts/analysis/pair_point_bits.py dump --run EXP-0254 --device cpu --out outputs/runs/ANA-HB214/pp_0254.npz
  python scripts/analysis/pair_point_bits.py compare outputs/runs/ANA-HB214/pp_0254.npz outputs/runs/ANA-HB214/pp_0282.npz \
      --out outputs/runs/ANA-HB214/pair_point_bits.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))

GROUPS = {
    "road / parking / sidewalk": [40, 44, 48, 49, 60],
    "terrain": [72],
    "building": [50],
    "fence / other structure": [51, 52],
    "vegetation": [70],
    "trunk / pole / sign": [71, 80, 81],
    "parked vehicles": [10, 11, 13, 15, 16, 18, 20],
    "people / riders": [30, 31, 32],
    "moving (252-259)": list(range(252, 260)),
    "unlabelled / outlier / other": [0, 1, 99],
}
KINDS = ["smooth", "slope", "step", "head"]
DISTS = ["< 10 m", "10-20 m", "20-40 m", ">= 40 m"]
LASERS = ["0-15 (top)", "16-31", "32-47", "48-63 (bottom)"]
MSGS = ["free", "same laser", "row above 1", "row above 2", "row above 3", "previous scan", "hypotheses",
        "no message (no previous)", "model has no messages"]
AGREES = ["< 0.5%", "0.5-2%", "2-10%", ">= 10%", "no pair"]
CHAINS = ["< 0.002", "0.002-0.01", "0.01-0.05", ">= 0.05", "short chain"]
PER_Q = {"msg0": MSGS, "agree": AGREES, "chain": CHAINS}


def decodable_groups(ctx: dict, model) -> dict:
    """Per point: msg0 / agree / chain codes (see the module doc) from a context with messages."""
    kinds = np.array(ctx["slot_kind"])
    ok = ctx["ok"].cpu().numpy()
    ls = ctx["ls_nb"].double().cpu().numpy()
    N = ok.shape[0]
    same_i, above_i = np.where(kinds == 0)[0], np.where(kinds == 1)[0]
    j0 = int(same_i[0])
    if getattr(model, "messages", False):
        m0 = ctx["f_slot"][:, j0, -7:].float().cpu().numpy()
        msg0 = np.where(ok[:, j0] & (m0.sum(1) > 0), m0.argmax(1), 7)
    else:
        msg0 = np.full(N, 8)
    d = np.abs(ls[:, above_i] - ls[:, [j0]])
    d[~(ok[:, above_i] & ok[:, [j0]])] = np.inf
    dmin = d.min(1) if len(above_i) else np.full(N, np.inf)
    agree = np.where(np.isinf(dmin), 4, np.digitize(np.where(np.isinf(dmin), 0, dmin), [0.005, 0.02, 0.1]))
    L, O = ls[:, same_i], ok[:, same_i]
    sd = np.abs(L[:, :-2] - 2 * L[:, 1:-1] + L[:, 2:])
    okd = O[:, :-2] & O[:, 1:-1] & O[:, 2:]
    cnt = okd.sum(1)
    sd = np.where(okd, sd, np.inf)
    srt = np.sort(sd, 1)
    med = srt[np.arange(N), np.maximum(cnt - 1, 0) // 2]          # lower median of the valid ones
    chain = np.where(cnt == 0, 4, np.digitize(np.where(cnt == 0, 0, med), [0.002, 0.01, 0.05]))
    return {"msg0": msg0.astype(np.uint8), "agree": agree.astype(np.uint8), "chain": chain.astype(np.uint8)}


def dump(a):
    from pcc.data import lidar
    from pcc.lattice.context import build_context
    from pcc.lattice.data import collate
    from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback, with_messages

    torch.set_num_threads(max(1, a.threads))
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", a.seqs.split(","), a.stride)]
    ds = frames_for(files, kw)
    lut = np.full(1 << 16, len(GROUPS) - 1, np.int64)
    for g, ids in enumerate(GROUPS.values()):
        lut[ids] = g
    bits = {f"{q:g}": [] for q in a.posq}
    dec = {f"{k}_q{q:g}": [] for q in a.posq for k in PER_Q}
    sem, kind, dist, laser_g, frame = [], [], [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            f = Path(files[i])
            raw = np.fromfile(f, dtype=np.float32).reshape(-1, 4)
            lab = np.fromfile(ROOT / "data/semantickitti_labels/sequences" / f.parent.parent.name / "labels"
                              / (f.stem + ".label"), dtype=np.uint32) & 0xFFFF
            b = collate([ds[i]])
            p = b["p"].numpy()
            assert len(p) == len(raw) == len(lab) and np.allclose(p, raw[:, :3].astype(np.float64), atol=1e-6), f
            laser = b["laser"].numpy()
            r = np.linalg.norm(p, axis=1)
            prev_same = np.r_[False, laser[1:] == laser[:-1]]
            rel = np.full(len(p), np.inf)
            rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
            kind.append(np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2))).astype(np.uint8))
            sem.append(lut[lab].astype(np.uint8))
            dist.append(np.digitize(r, [10.0, 20.0, 40.0]).astype(np.uint8))
            laser_g.append(np.clip(laser // 16, 0, 3).astype(np.uint8))
            frame.append(np.full(len(p), i, np.uint16))
            bd = {k_: v.to(a.device) for k_, v in b.items()}
            for q in a.posq:
                ctx = with_messages(with_feedback(build_context(bd, q, **kw), fb, bd, q, kw), model)
                model(ctx)
                rng, lat = (x.float().cpu().numpy() for x in model.last_parts)
                bits[f"{q:g}"].append((rng + lat).astype(np.float32))
                for k_, v_ in decodable_groups(ctx, model).items():
                    dec[f"{k_}_q{q:g}"].append(v_)
            print(i, f.parent.parent.name, f.stem, len(p),
                  " ".join(f"q{q}:{bits[q][-1].mean():.3f}" for q in bits), flush=True)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, run=a.run, files=np.array(files), posq=np.array(list(bits)),
                        sem=np.concatenate(sem), kind=np.concatenate(kind), dist=np.concatenate(dist),
                        laser=np.concatenate(laser_g), frame=np.concatenate(frame),
                        **{f"bits_q{q}": np.concatenate(v) for q, v in bits.items()},
                        **{k: np.concatenate(v) for k, v in dec.items()})
    print("wrote", out)


def compare(a):
    A, B = np.load(ROOT / a.ref), np.load(ROOT / a.new)
    assert list(A["files"]) == list(B["files"]), "the two dumps are not on the same frames"
    for k in ("sem", "kind", "dist", "laser", "frame"):
        assert np.array_equal(A[k], B[k]), k
    names = {"sem": list(GROUPS), "kind": KINDS, "dist": DISTS, "laser": LASERS}
    res = {"ref": str(A["run"]), "new": str(B["run"]), "frames": int(A["frame"].max()) + 1, "points": int(len(A["sem"]))}
    print(f"{res['new']} against {res['ref']}: {res['frames']} frames, {res['points']} points (model estimate, range "
          "+ lateral bits)")
    for q in A["posq"]:
        x, y = A[f"bits_q{q}"].astype(np.float64), B[f"bits_q{q}"].astype(np.float64)
        d = y - x
        tot, dtot = x.sum(), d.sum()
        fr = A["frame"]
        per_frame = np.bincount(fr, d) / np.bincount(fr, x)
        r = {"ref_bpp": float(x.mean()), "new_bpp": float(y.mean()), "change": float(dtot / tot),
             "frames_lower": float((per_frame < 0).mean()), "points_lower": float((d < 0).mean()), "groups": {}}
        print(f"\nposQ {q}: {x.mean():.4f} -> {y.mean():.4f} bits/pt ({dtot / tot:+.2%}); frames lower "
              f"{r['frames_lower']:.0%}, points lower {r['points_lower']:.0%}")
        hard = np.digitize(x, np.quantile(x, np.linspace(0.1, 0.9, 9)))
        mid = 0.5 * (x + y)
        hard_sym = np.digitize(mid, np.quantile(mid, np.linspace(0.1, 0.9, 9)))
        dl = [f"d{k + 1}" for k in range(10)]
        groups = dict(names, hard=dl, hard_sym=dl)
        extra = {"hard": hard, "hard_sym": hard_sym}
        for k_, labels_ in PER_Q.items():
            if f"{k_}_q{q}" in A.files:
                groups[k_] = labels_
                extra[k_] = A[f"{k_}_q{q}"]
        for gname, labels in groups.items():
            g = extra[gname] if gname in extra else A[gname]
            rows = []
            print(f"  {gname:6s} {'':26s} {'points':>7s} {'bits':>7s} {'ref':>6s} {'new':>6s} {'change':>7s} "
                  f"{'of the change':>13s} {'ratio':>6s}")
            for k, lab in enumerate(labels):
                m = g == k
                if not m.any():
                    continue
                row = dict(group=lab, points=float(m.mean()), bit_share=float(x[m].sum() / tot),
                           ref=float(x[m].mean()), new=float(y[m].mean()), change=float(d[m].sum() / x[m].sum()),
                           change_share=float(d[m].sum() / dtot) if dtot != 0 else None)
                row["ratio"] = row["change_share"] / row["bit_share"] if row["change_share"] is not None else None
                rows.append(row)
                print(f"  {'':6s} {lab:26s} {row['points']:7.1%} {row['bit_share']:7.1%} {row['ref']:6.2f} "
                      f"{row['new']:6.2f} {row['change']:+7.2%} {row['change_share']:13.1%} {row['ratio']:6.2f}")
            r["groups"][gname] = rows
        res[str(q)] = r
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(res, indent=1))
        print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--run", required=True)
    d.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    d.add_argument("--stride", type=int, default=200)
    d.add_argument("--seqs", default="08")
    d.add_argument("--device", default="cuda")
    d.add_argument("--threads", type=int, default=2)
    d.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("new")
    c.add_argument("--out", default=None)
    a = ap.parse_args()
    dump(a) if a.cmd == "dump" else compare(a)


if __name__ == "__main__":
    main()
