"""First pass of HB-164 (2026-12-14, ANA-0022 section 5): the rate cost of cutting the lasers into bands decoded in
parallel (a band's top laser loses its rows above), with a dev model trained without bands - the untrained cost, an
upper bound (sectors: +3.3..3.8% untrained -> +1.0..1.3% trained, 0195). Dev protocol: a model trained on 00-07, 09,
10 and frames of 08.

Per laser k: the bits of its points with the full context and with its rows above cut (every laser its own band), so
the untrained cost of any cut set is about the sum of its lasers' increases (exact layouts are evaluated too: the base
model's surprise feature of a cut laser also changes what the laser below sees).

  nice -n 19 env OMP_NUM_THREADS=2 python scripts/analysis/bands_firstpass.py --run EXP-0173b --n 10 \
      --layouts 32 16,32,48 8,16,24,32,40,48,56 --out outputs/runs/ANA-0022/bands_firstpass_0173b.json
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
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from train_lattice import load_config, load_fb_base, make_model, with_feedback  # noqa: E402

K = 64


def bits_of(model, kw, fb, b, q, bands):
    kws = dict(kw, bands=bands) if bands else kw
    fbk = (fb[0], dict(fb[1], bands=bands) if bands else fb[1]) if fb is not None else None
    bits = model(with_feedback(build_context(b, q, **kws), fbk, b, q, kws)).double()
    rng = model.last_parts[0].double() if getattr(model, "last_parts", None) is not None else bits
    lat = bits - rng
    lz = b["laser"].long().clamp(max=K - 1)
    return (torch.bincount(lz, weights=bits, minlength=K).numpy(), torch.bincount(lz, weights=lat, minlength=K).numpy(),
            torch.bincount(lz, minlength=K).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0173b")
    ap.add_argument("--seq", default="08")
    ap.add_argument("--posq", type=float, nargs="+", default=[4, 16, 64])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--layouts", nargs="*", default=["32", "16,32,48", "8,16,24,32,40,48,56"],
                    help="band starts per layout, comma separated")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{args.run}_*.yaml"))))
    assert cfg["data"]["train_seqs"] == "dev_train" or args.seq not in ("08",), "use a dev model on 08"
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    files = lidar.semantickitti_files(ROOT / "data/semantickitti", [args.seq], 1)
    files = files[:: max(1, len(files) // args.n)][: args.n]
    ds = LatticeFrames(files, temporal=kw.get("temporal", 0) > 0)
    layouts = {"full": None, "all_cut": tuple(range(1, K))}
    for s in args.layouts:
        layouts["bands_" + s.replace(",", "_")] = tuple(int(x) for x in s.split(","))
    acc = {f"{q:g}": {name: [np.zeros(K), np.zeros(K), np.zeros(K)] for name in layouts} for q in args.posq}
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            for q in args.posq:
                for name, bands in layouts.items():
                    t, la, n = bits_of(model, kw, fb, b, q, bands)
                    a = acc[f"{q:g}"][name]
                    a[0] += t
                    a[1] += la
                    a[2] += n
            msg = []
            for q in args.posq:
                a = acc[f"{q:g}"]
                tot = a["full"][0].sum()
                msg.append(f"posQ {q:g}: " + " ".join(f"{nm} {100 * (a[nm][0].sum() / tot - 1):+.2f}%"
                                                      for nm in layouts if nm != "full"))
            print(f"[{i + 1}/{len(ds)}] " + "; ".join(msg), flush=True)
    out = {}
    for q in args.posq:
        a = acc[f"{q:g}"]
        full = a["full"][0]
        tot, npts = full.sum(), a["full"][2].sum()
        d = a["all_cut"][0] - full                      # per laser: bits added when its rows above are cut
        res = dict(bpp_full=float(tot / npts), per_laser_delta_bits=d.tolist(), per_laser_full_bits=full.tolist(),
                   per_laser_points=a["full"][2].tolist(),
                   per_laser_rel=(d / np.maximum(full, 1)).tolist(), layouts={})
        for name, bands in layouts.items():
            if name == "full":
                continue
            exact = float(a[name][0].sum() / tot - 1)
            approx = float(d[list(bands)].sum() / tot) if bands else 0.0
            res["layouts"][name] = dict(exact=exact, sum_of_lasers=approx, bands=list(bands))
        out[f"{q:g}"] = res
        print(f"posQ {q:g}: {res['bpp_full']:.4f} bit/pt; " + ", ".join(
            f"{nm}: {100 * v['exact']:+.2f}% (sum of lasers {100 * v['sum_of_lasers']:+.2f}%)"
            for nm, v in res["layouts"].items()))
        rel = np.array(res["per_laser_rel"])
        order = np.argsort(rel[1:]) + 1
        print("   cheapest cuts (laser: +% of its bits): " + ", ".join(f"{k}: {100 * rel[k]:+.1f}" for k in order[:12]))
        print("   dearest cuts: " + ", ".join(f"{k}: {100 * rel[k]:+.1f}" for k in order[-6:]))
    if args.out:
        Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(ROOT / args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
