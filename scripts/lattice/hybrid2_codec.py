"""HB-205 + HB-206 (2026-12-20, ANA-0025 6): real bytes of the hybrid's second form (container HYB2) against the
adopted first form (HYB1 with HB-200's per-sector splits), on the same frames and splits.

Variants of the lattice part (the octree codes the rest of the frame):
  base        HB-200 as adopted: the file-azimuth sectors, rows re-based at their first lattice return, the codec's
              C++ steps (hybrid_codec.py --sector-choice), container HYB1 - with the wrap of rows moved past +pi
              (found here, 2026-12-20; hybrid_codec.py's docstring);
  base1       base with that fixed (hybrid_codec.turned; the container lists the turned lasers) - the same lattice
              stream as base where no row wraps (reused);
  nominal     the nominal-azimuth sectors and rows not re-based, nothing else (the first lattice unit sent);
  hb206       the nominal-azimuth sectors, rows not re-based, the steps over the lattice units (pcc.lattice.hybrid2);
  hb205_206   hb206 + the phase anchors at the restarts (D = 1 mrad, gap 128 units);
  hb205       the anchors with the steps over every unit (the nominal sectors kept) - the decomposition.

  lattice   (CPU) per frame, rate and variant: the lattice stream's bytes, its coded items' ideal bits and the model's
            estimate on the same part (with the anchored predictions for the anchored variants); --decode N: decode
            the shard's first N frames and compare the voxels;
  octree    (GPU) the octree parts' real bytes (AnyPcc + cone 0202, the reference coder; decoded and compared) for each
            variant's split, and the totals with the containers (HYB1: 9 bytes, HYB2: 10 + n_sec / 2).

  python scripts/lattice/hybrid2_codec.py lattice --shard 0 --shards 4 --decode 1
  python scripts/lattice/hybrid2_codec.py octree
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
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "third_party" / "AnyPcc" / "src"))
from pcc.lattice import codec, hybrid2  # noqa: E402
from pcc.lattice.context import UNIT, build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402

OUT = ROOT / "outputs/runs/ANA-HB205"
CHOICE = ROOT / "outputs/runs/ANA-HB199/sec_choice_EXP-0254_s20_lam45_fr300.json"
VARIANTS = {"base": None, "base1": None, "hb206": dict(D=None, skip=True), "hb205_206": dict(D=1e-3, skip=True),
            "hb205": dict(D=1e-3, skip=False), "nominal": dict(D=None, skip=False)}


def frames(a) -> list[str]:
    from laser_split_sectors import files_for
    choice = json.loads(CHOICE.read_text())
    files = [f for f in files_for(20, "dev") if f in choice][:: a.every]
    if a.only:
        files = [f for f in files if Path(f).stem in a.only]
    return files[a.shard:: a.shards]


def file_keep(b: dict, Ls, n_sec: int) -> np.ndarray:
    """HB-200's lattice part: the file azimuth's bin (laser_split_sectors.az_bin, 32 bins)."""
    from laser_split_sectors import NB, az_bin
    p = b["p"].numpy()
    return b["laser"].numpy() < np.asarray(Ls)[az_bin(p[:, 0], p[:, 1]) // (NB // n_sec)]


def side_of(b: dict) -> dict:
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    return {k_: np.array([b[k_].numpy()[ix[0]] for ix in idx]) for k_ in ("th0", "a", "c")}


def lattice_main(a):
    from hybrid_codec import parse_turn, rebase_rows, subset, turn_bytes, turned
    from train_lattice import load_config, load_fb_base, make_model, with_feedback, with_messages
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    kw = dict(kw, **json.loads(a.kw))
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    ckw = {k_: v for k_, v in kw.items() if k_ not in ("lat_edge", "lat_canon", "lat_canon_rng", "lat_canon_tau", "units", "hdr_table")}
    choice = json.loads(CHOICE.read_text())
    files = frames(a)
    out = OUT / f"hyb2_lattice_{a.run}{a.tag}_s{a.shard}of{a.shards}.json"
    rows = json.loads(out.read_text()) if (a.resume and out.exists()) else []
    done = {(r["file"], r["posq"], r["variant"]) for r in rows}
    t_start = time.time()
    for fi, f in enumerate(files):
        b = collate([LatticeFrames([f], h_off=float(kw.get("h_off", 0.0)))[0]])
        side_all = side_of(b)
        K = len(side_all["a"])
        n = len(b["p"])
        for q in a.posq:
            key = f"{q:g}_{a.n_sec}"
            Ls = choice[f][key]["Ls"]
            if min(Ls) >= K or max(Ls) == 0:
                continue                                        # one part only: no hybrid
            for v in a.variants:
                if (f, q, v) in done:
                    continue
                t0 = time.perf_counter()
                ovr = None
                turn = []
                if v in ("base", "base1"):
                    keep = file_keep(b, Ls, a.n_sec)
                    bt = subset(b, torch.from_numpy(keep))
                    bt_c, side_l, turn = rebase_rows(bt, side_all)          # re-based rows (hybrid_codec.py)
                    prev_base = next((r for r in rows if r["file"] == f and r["posq"] == q and r["variant"] == "base"), None)
                    if v == "base1" and not turn and prev_base is not None:
                        r = dict(prev_base, variant="base1", container=10, turned=[])     # the same lattice stream
                        rows.append(r)
                        out.write_text(json.dumps(rows))
                        continue
                    with turned(turn if v == "base1" else []):
                        s_lat, se = codec.encode(model, kw, bt_c, q, fb, side_all=side_l)
                    extra = dict(container=(10 + len(turn)) if v == "base1" else 9, turned=turn)
                else:
                    cv = VARIANTS[v]
                    s_lat, keep, se = hybrid2.encode_part(model, kw, b, q, side_all, a.n_sec, Ls, fb, D=cv["D"],
                                                          skip=cv["skip"])
                    bt = subset(b, torch.from_numpy(keep))
                    if cv["D"]:
                        ovr = se.pop("ovr")
                    extra = dict(restarts=se.get("restarts", 0), n_anchors=len(se.get("anchors", [])),
                                 container=10 + (a.n_sec + 1) // 2)
                enc_s = time.perf_counter() - t0
                with torch.no_grad():                           # the model's estimate on the part (the codec's inputs)
                    bb = dict(bt) if ovr is None else dict(bt, th_pred_ovr=torch.from_numpy(ovr))
                    ctx = with_messages(with_feedback(build_context(bb, q, **ckw), fb, bb, q, kw), model)
                    est_model = float(model(ctx).double().sum())
                ok = None
                if fi < a.decode:
                    if v in ("base", "base1"):
                        with turned(parse_turn(turn_bytes(turn))[0] if v == "base1" else []):
                            vox, _ = codec.decode(model, kw, s_lat, fb)
                    else:
                        vox, _ = hybrid2.decode_part(model, kw, s_lat, a.n_sec, Ls, fb, D=VARIANTS[v]["D"],
                                                     skip=VARIANTS[v]["skip"])
                    vin = np.round((bt["p"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64)
                    ok = bool(vox.shape == vin.shape and (vox == vin).all())
                eb = {k_: float(x) for k_, x in se["est_bits"].items()}
                r = dict(file=f, frame=Path(f).stem, posq=q, variant=v, n=n, n_lat=int(keep.sum()),
                         lat_bytes=len(s_lat), header_bytes=se["header_bytes"], est_bits=eb, est_model=est_model,
                         lat3=bool(se["lat3"]), enc_s=enc_s, lossless=ok, **extra)
                rows.append(r)
                print(json.dumps({k_: (round(x, 1) if isinstance(x, float) else x) for k_, x in r.items()
                                  if k_ not in ("file", "est_bits")}) + f" ({time.time() - t_start:.0f} s)", flush=True)
                OUT.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(rows))


def octree_main(a):
    from hybrid_codec import anypcc_framing, octree_coder, side_sensor
    from train_lattice import load_config, make_model
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    _, kw = make_model(cfg["model"])
    coder, wrap, est_model = octree_coder(a.weights, a.cone_max_mm, "raw" if a.cond else None,
                                          a.max_prev_mm if a.cond else 512.0)
    lat = []
    for p_ in sorted(OUT.glob(f"hyb2_lattice_{a.run}_s*of*.json")):
        lat += json.loads(p_.read_text())
    by_file: dict = {}
    for r in lat:
        by_file.setdefault(r["file"], []).append(r)
    out = OUT / f"hyb2_octree_{a.run}{a.tag}.json"
    rows = json.loads(out.read_text()) if (a.resume and out.exists()) else []
    done = {(r["file"], r["posq"], r["variant"]) for r in rows}
    choice = json.loads(CHOICE.read_text())
    t_start = time.time()
    for f, rs in by_file.items():
        if a.only and Path(f).stem not in a.only:
            continue
        b = collate([LatticeFrames([f], h_off=float(kw.get("h_off", 0.0)))[0]])
        side_all = side_of(b)
        a_, c_ = np.asarray(side_all["a"], dtype=np.float64), np.asarray(side_all["c"], dtype=np.float64)
        ka, kc = codec.side_scales(a_, c_)
        codes = codec.quant_side(np.asarray(side_all["th0"], dtype=np.float64), a_, c_, ka, kc)
        m = b["m"].numpy()[0]
        st = codec.FrameState(1.0, [0] * len(a_), *codes, m, [np.zeros(0, np.int64)] * len(a_), side_scale=(ka, kc))
        side = dict(K=len(a_), n=st.n, th0=st.th0, a=st.a, c=st.c, m=st.m)   # the lattice header's values
        p = b["p"].numpy()
        cache: dict = {}                       # one octree stream per distinct split (file bins / nominal sectors)
        for r in rs:
            if (f, r["posq"], r["variant"]) in done:
                continue
            q = float(r["posq"])
            Ls = choice[f][f"{q:g}_{a.n_sec}"]["Ls"]
            form = "file" if r["variant"] in ("base", "base1") else "nominal"
            keep = file_keep(b, Ls, a.n_sec) if form == "file" else hybrid2.lattice_keep(b, side_all, a.n_sec, Ls)
            assert int(keep.sum()) == r["n_lat"]
            if (q, form) not in cache:
                v_o = np.unique(np.round((p[~keep] * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
                sens = side_sensor(side)
                if a.cond and keep.any():         # HB-207: the lattice part (decoded first) as the prior's raw cue
                    v_l = np.unique(np.round((p[keep] * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
                    sens.update(prev=(v_l.astype(np.float64) * q - OFF_MM) / 1000.0, T=np.eye(4), prev_q=q)
                wrap.posq = q
                wrap.sensor = dict(sens)
                s_o, _ = coder.compress(v_o.astype(np.float32), return_metadata=True)
                wrap.sensor = dict(sens)          # the decoder's own copy (no cached cue)
                dec_o, _ = coder.decompress(s_o)
                dec_o = np.unique(np.round(np.asarray(dec_o)).astype(np.int64), axis=0)
                cache[(q, form)] = (s_o, dec_o.shape == v_o.shape and bool((dec_o == v_o).all()))
            s_oct, oct_ok = cache[(q, form)]
            cont = r.get("container", 9 if r["variant"] == "base" else 10 + (a.n_sec + 1) // 2)
            tot = cont + r["lat_bytes"] + len(s_oct)
            row = dict(file=f, frame=r["frame"], posq=q, variant=r["variant"], n=r["n"], oct_bytes=len(s_oct),
                       oct_framing=anypcc_framing(s_oct), oct_ok=oct_ok, lat_bytes=r["lat_bytes"], container=cont,
                       bpp=8.0 * tot / r["n"])
            rows.append(row)
            print(json.dumps({k_: (round(x, 4) if isinstance(x, float) else x) for k_, x in row.items() if k_ != "file"})
                  + f" ({time.time() - t_start:.0f} s)", flush=True)
            out.write_text(json.dumps(rows))
    summarize(rows)


def summarize(rows):
    tab: dict = {}
    for r in rows:
        tab.setdefault((r["file"], r["posq"]), {})[r["variant"]] = r["bpp"]
    for ref in ("base", "base1"):
        for q in sorted({r["posq"] for r in rows}):
            for v in [x for x in VARIANTS if x != ref]:
                pairs = [(t[ref], t[v]) for (f, q_), t in tab.items() if q_ == q and ref in t and v in t]
                if not pairs:
                    continue
                bs, vs = np.array(pairs).T
                rel = vs / bs - 1
                print(f"against {ref}: posQ {q:g} {v}: {len(pairs)} frames, {bs.mean():.4f} -> {vs.mean():.4f} bpp "
                      f"({100 * (vs.mean() / bs.mean() - 1):+.2f}%, median {100 * np.median(rel):+.2f}%, "
                      f"lower on {100 * np.mean(rel < 0):.0f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["lattice", "octree"])
    ap.add_argument("--run", default="EXP-0254")
    ap.add_argument("--kw", default='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}')
    ap.add_argument("--posq", type=float, nargs="+", default=[32.0, 64.0])
    ap.add_argument("--n-sec", type=int, default=16)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--decode", type=int, default=0, help="decode the shard's first N frames and compare")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="frame stems (a check on chosen frames)")
    ap.add_argument("--tag", default="", help="output name tag (e.g. _check: not read by the octree step)")
    ap.add_argument("--weights", default="outputs/runs/EXP-0202/model_final.pt")
    ap.add_argument("--cone-max-mm", type=float, default=512.0)
    ap.add_argument("--cond", action="store_true", help="octree: --weights is lattice-conditioned (HB-207, EXP-0262): "
                    "the variant's lattice part goes to the prior's raw cue (identity pose); use --tag for the output")
    ap.add_argument("--max-prev-mm", type=float, default=4096.0)
    a = ap.parse_args()
    lattice_main(a) if a.what == "lattice" else octree_main(a)


if __name__ == "__main__":
    main()
