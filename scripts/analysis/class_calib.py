"""ANA-0024 4.17 (2026-12-19): is the vegetation cost irreducible given the lattice's context, or would knowing the kind
of region help? Diagnostic with oracle labels (not decodable, never a result).

Per point, the trained model's range mixture (logistic in log range, LatticeRangeModel.mixture) gives the CDF at the
coded interval's edges, F(lo) and F(hi); the point's randomized PIT is uniform on [F(lo), F(hi)]. A model is calibrated
on any group of points it can tell apart: their PIT is uniform. A group whose PIT is not uniform is one the model mixes
with others. A monotone recalibration per group (the group's PIT density, B equal bins, as a map of the CDF; fitted on
the even frames, reported on the odd ones) gives a lower bound on what knowing the group would save:
  - all points: the global calibration (about 0 for a trained model);
  - the SemanticKITTI class groups of class_bits.py (oracle): what knowing the region's kind adds through the shape;
  - decodable buckets: the spread of the valid neighbours' ranges on the target ray, and the mean prediction error of
    the decoded neighbours (the geo-surprise slot feature) - does the model already use what the decoder has?
  - class within the spread bucket: does the class add anything beyond the decodable bucket?
The recalibrated probability is P' = P * mean of the density over [F(lo), F(hi)] (P = 2^-bits from the model); per
point the PIT also gives the direction of the miss (PIT > 0.5: the surface was farther than the model's median).

  python scripts/analysis/class_calib.py --run EXP-0238 --posq 4 16 64 --stride 200 --out outputs/runs/ANA-0024/class_calib_0238.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from class_bits import GROUPS  # noqa: E402
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback, with_messages  # noqa: E402


def mixture_cdf(logit, mu, log_s, x):
    """F(x) of the logistic mixture (float64; -inf logits are absent components)."""
    w = torch.softmax(logit, 1)
    return (w * torch.sigmoid((x[:, None] - mu) / torch.exp(log_s))).sum(1)


def bin_overlap(flo, fhi, B):
    """(N, B): the share of each point's PIT interval [flo, fhi] in each of B equal bins (a point interval -> its bin)."""
    e = np.linspace(0.0, 1.0, B + 1)
    L = np.clip(np.minimum(fhi[:, None], e[None, 1:]) - np.maximum(flo[:, None], e[None, :-1]), 0.0, None)
    w = fhi - flo
    point = w < 1e-12
    out = np.where(point[:, None], 0.0, L / np.where(point, 1.0, w)[:, None])
    if point.any():
        idx = np.clip((0.5 * (flo + fhi)[point] * B).astype(np.int64), 0, B - 1)
        out[np.flatnonzero(point), idx] = 1.0
    s = out.sum(1, keepdims=True)
    return out / np.where(s > 0, s, 1.0)


def recal_gain(ov, bits, key, train, alpha=1.0):
    """Bits saved on the test points (~train) by a per-key PIT density fitted on the train points: (saved bits per test
    point, per key {key: (n_test, saved per point, mean PIT on test)})."""
    B = ov.shape[1]
    saved = np.zeros(len(bits))
    per = {}
    for k in np.unique(key):
        m = key == k
        tr, te = m & train, m & ~train
        if not te.any():
            continue
        mass = ov[tr].sum(0)
        dens = (mass + alpha) / (mass.sum() + B * alpha) * B
        s = np.log2(np.maximum((ov[te] * dens[None, :]).sum(1), 1e-300))
        saved[te] = s
        per[int(k)] = (int(te.sum()), float(s.mean()))
    return saved, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0238")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--seqs", default="08")
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", a.seqs.split(","), a.stride)]
    ds = frames_for(files, kw)
    names = list(GROUPS)
    lut = np.full(1 << 16, len(GROUPS) - 1, np.int64)
    for g, ids in enumerate(GROUPS.values()):
        lut[ids] = g
    acc = {f"{q:g}": {k: [] for k in ("rng", "lat", "flo", "fhi", "spread", "surp")} for q in a.posq}
    grp_all, frame_all = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            f = Path(files[i])
            raw = np.fromfile(f, dtype=np.float32).reshape(-1, 4)
            lab = np.fromfile(ROOT / "data/semantickitti_labels/sequences" / f.parent.parent.name / "labels"
                              / (f.stem + ".label"), dtype=np.uint32) & 0xFFFF
            b = collate([ds[i]])
            p = b["p"].numpy()
            assert len(p) == len(raw) == len(lab) and np.allclose(p, raw[:, :3].astype(np.float64), atol=1e-6), f
            grp_all.append(lut[lab])
            frame_all.append(np.full(len(p), i))
            bd = {k_: v.to(a.device) for k_, v in b.items()}
            for q in a.posq:
                ctx = with_messages(with_feedback(build_context(bd, q, **kw), fb, bd, q, kw), model)
                model(ctx)
                rng, lat = (x.cpu().numpy() for x in model.last_parts)
                _, logit, mu, log_s = model.mixture(ctx)
                flo = mixture_cdf(logit, mu, log_s, ctx["lo"].double()).cpu().numpy()
                fhi = mixture_cdf(logit, mu, log_s, ctx["hi"].double()).cpu().numpy()
                chk = -np.log2(np.maximum(fhi - flo, 1e-300))
                big = rng < 25.0
                assert np.median(np.abs(chk[big] - rng[big])) < 1e-3, np.median(np.abs(chk[big] - rng[big]))
                ok = ctx["ok"].cpu().numpy()
                ls = ctx["ls_nb"].double().cpu().numpy()
                n_ok = ok.sum(1)
                mean = np.where(ok, ls, 0.0).sum(1) / np.maximum(n_ok, 1)
                var = np.where(ok, (ls - mean[:, None]) ** 2, 0.0).sum(1) / np.maximum(n_ok - 1, 1)
                spread = np.where(n_ok >= 2, np.sqrt(var), -1.0)
                fs = ctx["f_slot"].cpu().numpy()
                surp = np.where(n_ok > 0, np.where(ok, fs[:, :, 5], 0.0).sum(1) / np.maximum(n_ok, 1), -1.0) \
                    if kw.get("geo_surprise") else np.zeros(len(p))
                d = acc[f"{q:g}"]
                for k_, v in (("rng", rng), ("lat", lat), ("flo", flo), ("fhi", fhi), ("spread", spread),
                              ("surp", surp)):
                    d[k_].append(v)
            print(i, len(p), flush=True)
    grp, frame = np.concatenate(grp_all), np.concatenate(frame_all)
    train = frame % 2 == 0
    out = {}
    for qs, d in acc.items():
        c = {k: np.concatenate(v) for k, v in d.items()}
        rng, tot = c["rng"], c["rng"] + c["lat"]
        flo, fhi = np.clip(c["flo"], 0.0, 1.0), np.clip(c["fhi"], 0.0, 1.0)
        ov = bin_overlap(flo, np.maximum(fhi, flo), a.bins)
        pit = 0.5 * (flo + fhi)
        te = ~train
        T = tot[te].sum()

        def quart(x, valid):
            qs_ = np.quantile(x[train & valid], [0.25, 0.5, 0.75])
            return np.where(valid, 1 + np.searchsorted(qs_, x), 0)

        keys = {
            "all": np.zeros(len(rng), np.int64),
            "class (oracle)": grp,
            "spread quartile": quart(c["spread"], c["spread"] >= 0),
            "surprise quartile": quart(c["surp"], c["surp"] >= 0),
        }
        keys["spread x surprise"] = keys["spread quartile"] * 5 + keys["surprise quartile"]
        keys["class x spread x surprise (oracle)"] = grp * 25 + keys["spread x surprise"]
        res = {}
        print(f"\nposQ {qs}: test (odd frames) {te.sum()} points, model {tot[te].mean():.3f} bits/pt "
              f"(range {rng[te].mean():.3f}); recalibration by group, fitted on the even frames ({a.bins} bins):")
        for name, key in keys.items():
            saved, per = recal_gain(ov, rng, key, train)
            res[name] = dict(saved_per_pt=float(saved[te].mean()), saved_share=float(saved[te].sum() / T))
            print(f"  {name:38s} saves {saved[te].mean():6.3f} bits/pt = {saved[te].sum() / T:6.2%} of the model's bits")
            if name == "class (oracle)":
                rows = []
                for g, nm in enumerate(names):
                    m = te & (grp == g)
                    if not m.any():
                        continue
                    h = np.histogram(pit[m], bins=10, range=(0, 1))[0] / m.sum()
                    rows.append(dict(cls=nm, n=int(m.sum()), bits=float(tot[m].mean()), saved=float(saved[m].mean()),
                                     saved_share_of_class=float(saved[m].sum() / tot[m].sum()),
                                     mean_pit=float(pit[m].mean()), pit_hist10=[float(x) for x in h]))
                    print(f"     {nm:30s} {m.mean() / te.mean():6.1%} of pts, {tot[m].mean():5.2f} bits/pt, saves "
                          f"{saved[m].mean():6.3f} ({saved[m].sum() / tot[m].sum():6.2%} of the class); mean PIT "
                          f"{pit[m].mean():.3f}; PIT deciles " + " ".join(f"{x:.2f}" for x in h))
                res[name]["per_class"] = rows
        out[qs] = res
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
