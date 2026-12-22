"""The final system's real bytes on every test frame (2026-12-21, the review of 12-21 section 4.1, ANA-0026).

The round-1220 tables scale the estimates by real / estimate ratios measured on samples of the same test set. Here each
(frame, rate) of the 413 test frames is written for real with the coder the table's system chose for it
(final_tables.py --dump-choice: lattice / octree / hyb1 (one split) / hyb16 (16 sectors)); the bytes of every stream
are counted (plus one frame byte for the mode), and a pre-specified sample (frame index % --decode-every == 0, in the
test file order) is decoded in a fresh decoder state and compared with the input's voxel set, with the times.

Intra configurations (F1 0257 / F2 0258): the lattice with the final real bytes' settings (the encoder's choices, the
edge escape, the compact header; tiles: lead 6), the octree 0202 with its side information written in front
(as EXP-0202w), the hybrid HYB1 as hybrid_codec.py (rows re-based, turned lasers listed; the octree part's side
information from the lattice part's header).

  python scripts/analysis/system_real.py --run EXP-0258 --shard 0 --shards 2 --out outputs/runs/ANA-0026/sysreal_EXP-0258_s0of2.json

Inter configurations (2026-12-22, F3 0259 / F4 0260; ANA-0029: F4 on real bytes like F2): each frame references its
immediate previous scan as the decoder holds it (the voxel set at the same posQ) with the relative pose of the test
protocol (ICP on 11-21, as the round's tables). The lattice streams carry the pose (24 bytes); the octree (0203,
--prev both) gets the previous scan's cues from the reference voxels, the pose and the previous frame's side state (as
hybrid_codec.py: the side state an octree frame would carry); an octree-only frame writes the pose in its side
information. Without a previous scan (a sequence's first scan) the frame is coded without a reference, as the tables.

  python scripts/analysis/system_real.py --run EXP-0260 --octree outputs/runs/EXP-0203/model_final.pt --prev both \
      --shard 0 --shards 2 --out outputs/runs/ANA-0029/sysreal_EXP-0260_s0of2.json
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/lattice", "scripts/anypcc", "scripts/analysis", "third_party/AnyPcc/src"):
    sys.path.insert(0, str(ROOT / p))

OFF = 131072.0
N_SEC = 16


def voxset(xyz: np.ndarray, posq: float) -> np.ndarray:
    return np.unique(np.round((np.asarray(xyz, dtype=np.float64) * 1000.0 + OFF) / posq).astype(np.int64), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0258")
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--choice", default="outputs/runs/ANA-0026/choice_1220_v2.json")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 8.0, 16.0, 32.0, 64.0])
    ap.add_argument("--kw", default='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}')
    ap.add_argument("--octree", default="outputs/runs/EXP-0202/model_final.pt")
    ap.add_argument("--prev", default=None, choices=["raw", "render", "both"],
                    help="inter configurations: the octree's previous-scan cues (0203: both)")
    ap.add_argument("--lead", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--decode-every", type=int, default=10)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pairs", default=None, help="JSON file of [frame index, posQ] pairs: only these, all decoded (2026-12-22, the extra decodes of ANA-0029 section 1: the odd shard, octree-only, laser-count and wrap cases)")
    ap.add_argument("--hyb2", action="store_true",
                    help="2026-12-22 (ANA-0029, the next round): the 16-sector hybrid rows as HYB2 (pcc.lattice.hybrid2: "
                         "nominal-azimuth sectors, skipped steps, the restarts' phase anchors; adopted on dev, ANA-0025 "
                         "7.4) instead of HYB1, with the same splits")
    ap.add_argument("--dev-choice", default=None,
                    help="2026-12-22: a check on dev frames instead of the test table: laser_split_sectors' choice file "
                         "({file: {'<posq>_16': {'Ls': [...]}}}); every listed (frame, rate) as a 16-sector hybrid, all decoded")
    ap.add_argument("--dev-limit", type=int, default=0, help="with --dev-choice: the first N frames")
    ap.add_argument("--dev-stride", type=int, default=1,
                    help="2026-12-23: with --dev-choice, every k-th listed frame (sorted), before --dev-limit")
    ap.add_argument("--dev-decode", type=int, default=1,
                    help="2026-12-23: with --dev-choice, decode every k-th of those frames (1: all, 0: none - bytes only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from final_tables import key
    from hybrid_codec import MAGIC, octree_coder, parse_turn, rebase_rows, side_sensor, subset, turn_bytes, turned
    from pcc.anypcc.side import model_sensor, side_decode, side_encode, side_state
    from pcc.data import lidar
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate, sensor_for
    from train_lattice import load_config, load_fb_base, make_model
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    inter_cfg = bool(kw.get("temporal"))
    assert inter_cfg == (a.prev is not None), "inter configurations need the octree's --prev (and intra ones none)"
    assert not (inter_cfg and a.hyb2), "HYB2 is intra only for now"
    kw = dict(kw, **json.loads(a.kw))
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    coder, wrap, _ = octree_coder(a.octree, 512.0, a.prev)
    if a.dev_choice:                                     # a dev check: the listed frames' hybrid rows only
        dc = json.loads((ROOT / a.dev_choice).read_text())
        files = sorted(dc)[:: a.dev_stride][: a.dev_limit or None]
        choice = {f"{q:g}": {key(f): (dict(kind="hyb16", Ls=dc[f][f"{q:g}_16"]["Ls"], est_bpp=None)
                                       if f"{q:g}_16" in dc[f] else dict(kind="skip", est_bpp=None)) for f in files}
                  for q in a.posq}
        a.decode_every = a.dev_decode
    else:
        choice = json.loads((ROOT / a.choice).read_text())[a.run][a.dataset]
        files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", lidar.KITTI_TEST, 10)
                 if int(Path(f).stem) % 50 == 0]
        assert len(files) == 413, len(files)
    todo = [(i, f) for i, f in enumerate(files)][a.shard:: a.shards]
    only = None
    if a.pairs:
        only = {(int(i), float(q)) for i, q in json.loads((ROOT / a.pairs).read_text())}
        todo = [(i, f) for i, f in enumerate(files) if any(i == j for j, _ in only)]
    if a.limit:
        todo = todo[: a.limit]
    out = ROOT / a.out
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(r["key"], r["posq"]) for r in rows}
    t_all = time.time()
    for i, f in todo:
        k = key(f)
        b = None
        for q in a.posq:
            if (k, q) in done or (only is not None and (i, float(q)) not in only):
                continue
            c = choice[f"{q:g}"][k]
            kind = c["kind"]
            if kind == "skip":
                continue
            dec = (a.decode_every > 0 and i % a.decode_every == 0) or only is not None
            if b is None:
                b = collate([LatticeFrames([f], temporal=inter_cfg, h_off=float(kw.get("h_off", 0.0)))[0]])
                xyz, laser = b["p"].numpy(), b["laser"].numpy()
                K = int(laser.max()) + 1
                vin = {}
                has_prev = inter_cfg and len(b["pp"]) > 0
                prev_side = (side_state(sensor_for(str(Path(f).with_name(f"{int(Path(f).stem) - 1:06d}.bin")), 0.0))
                             if has_prev else None)       # the previous frame's side state, as its own frame carries it
            vin.setdefault(q, voxset(xyz, q))
            pv = ref = None
            if has_prev:                                  # the previous scan as the decoder holds it (same posQ)
                pv = np.round((b["pp"].numpy() * 1000.0 + OFF) / q).astype(np.int64)
                ref = np.unique(pv, axis=0)
            inter_of = (lambda T: None if T is None else dict(T=T, ref=ref, prev_side=prev_side, posq=float(q)))  # noqa: E731
            r = dict(key=k, idx=i, posq=q, kind=kind, n=int(len(xyz)), est_bpp=c["est_bpp"], decoded=dec)
            t0 = time.time()
            if kind == "lattice":
                body, se = codec.encode(model, kw, b, q, fb, free=True, lead=a.lead, device=a.device)
                r["enc_s"] = time.time() - t0
                if dec:
                    vox, sd = codec.decode(model, kw, body, fb, lead=a.lead, device=a.device, prev_vox=pv)
                    rec = np.unique(np.asarray(vox, dtype=np.int64), axis=0)
                    r["dec_s"] = sd["dec_s"]
            elif kind == "octree":
                h = side_encode(sensor_for(f, 0.0), b["T"].numpy()[0] if has_prev else None)
                side, Tq, hl = side_decode(h)
                wrap.posq = q
                wrap.sensor = model_sensor(side, Tq, *((ref, prev_side) if Tq is not None else (None, None)), q)
                bs, _ = coder.compress(vin[q].astype(np.float32), return_metadata=True)
                body = h + bs
                r["enc_s"] = time.time() - t0
                if dec:
                    t1 = time.time()
                    side, Tq, hl = side_decode(body)
                    wrap.sensor = model_sensor(side, Tq, *((ref, prev_side) if Tq is not None else (None, None)), q)
                    xo, _ = coder.decompress(body[hl:])
                    rec = np.unique(np.round(np.asarray(xo, dtype=np.float64)).astype(np.int64), axis=0)
                    r["dec_s"] = time.time() - t1
            elif kind == "hyb16" and a.hyb2:              # HYB2 (ANA-0025 7.4, the adopted hb205_206 form)
                from pcc.lattice import hybrid2
                Ls = list(c["Ls"])
                idx = [np.where(laser == kk)[0] for kk in range(K)]
                side_all = {k_: np.array([b[k_].numpy()[ix[0]] for ix in idx]) for k_ in ("th0", "a", "c")}
                s_lat, keep, se = hybrid2.encode_part(model, kw, b, q, side_all, N_SEC, Ls, fb, device=a.device,
                                                      D=1e-3, skip=True, lead=a.lead, free=True)
                from seq_switch_test2 import header_side
                side_h, _ = header_side(s_lat, kw)
                wrap.posq, wrap.sensor = q, side_sensor(side_h, None)
                v_o = voxset(xyz[~keep], q)
                s_oct, _ = coder.compress(v_o.astype(np.float32), return_metadata=True)
                body = hybrid2.pack(N_SEC, Ls, 1, s_lat, s_oct)
                r.update(enc_s=time.time() - t0, lat_bytes=len(s_lat), oct_bytes=len(s_oct), hyb2=True,
                         container_bytes=len(body) - len(s_lat) - len(s_oct), restarts=se.get("restarts", 0))
                if dec:
                    t1 = time.time()
                    n_sec, Ls_d, flags, s_lat_d, s_oct_d = hybrid2.unpack(body)
                    vox_l, sd = hybrid2.decode_part(model, kw, s_lat_d, n_sec, Ls_d, fb, device=a.device,
                                                    D=1e-3 if flags & 1 else None, skip=not (flags & 2), lead=a.lead)
                    wrap.sensor = side_sensor(sd["side"], None)
                    xo, _ = coder.decompress(s_oct_d)
                    v_od = np.unique(np.round(np.asarray(xo, dtype=np.float64)).astype(np.int64), axis=0)
                    rec = np.unique(np.concatenate([np.asarray(vox_l, dtype=np.int64), v_od]), axis=0)
                    r["dec_s"] = time.time() - t1
            else:                                         # hyb1 / hyb16: HYB1 as hybrid_codec.py
                Ls = list(c["Ls"])
                idx = [np.where(laser == kk)[0] for kk in range(K)]
                side_all = {k_: np.array([b[k_].numpy()[ix[0]] for ix in idx]) for k_ in ("th0", "a", "c")}
                if kind == "hyb16":
                    bins = np.clip(((np.arctan2(xyz[:, 1], xyz[:, 0]) + np.pi) / (2 * np.pi) * 32).astype(np.int64),
                                   0, 31)
                    keep = torch.from_numpy(laser < np.asarray(Ls)[bins // (32 // N_SEC)])
                    bt, side_l, turn = rebase_rows(subset(b, keep), side_all)
                    L_byte, tb = 255, turn_bytes(turn)
                else:
                    L1 = int(Ls[0])
                    keep = torch.from_numpy(laser < L1)
                    bt, side_l, turn, L_byte, tb = subset(b, keep), side_all, [], L1, b""
                with turned(turn):
                    s_lat, se = codec.encode(model, kw, bt, q, fb, free=True, lead=a.lead, device=a.device,
                                             side_all=side_l)
                from seq_switch_test2 import header_side
                side_h, T_h = header_side(s_lat, kw)
                wrap.posq, wrap.sensor = q, side_sensor(side_h, inter_of(T_h if has_prev else None))
                v_o = voxset(xyz[~keep.numpy()], q)
                s_oct, _ = coder.compress(v_o.astype(np.float32), return_metadata=True)
                body = MAGIC + struct.pack("<BI", L_byte, len(s_lat)) + tb + s_lat + s_oct
                r.update(enc_s=time.time() - t0, lat_bytes=len(s_lat), oct_bytes=len(s_oct), turned=list(turn),
                         container_bytes=len(body) - len(s_lat) - len(s_oct))
                if dec:
                    t1 = time.time()
                    Lb, n_lat = struct.unpack_from("<BI", body, 4)
                    off, tl = 9, []
                    if Lb == 255:
                        tl, off = parse_turn(body, off)
                    with turned(tl):
                        vox_l, sd = codec.decode(model, kw, body[off:off + n_lat], fb, lead=a.lead, device=a.device,
                                                 prev_vox=pv)
                    wrap.sensor = side_sensor(sd["side"], inter_of(sd.get("T") if has_prev else None))
                    xo, _ = coder.decompress(body[off + n_lat:])
                    v_od = np.unique(np.round(np.asarray(xo, dtype=np.float64)).astype(np.int64), axis=0)
                    rec = np.unique(np.concatenate([np.asarray(vox_l, dtype=np.int64), v_od]), axis=0)
                    r["dec_s"] = time.time() - t1
            nbytes = 1 + len(body)                        # the frame byte (the mode) + the stream
            r.update(bytes=nbytes, bpp=8.0 * nbytes / len(xyz))
            if dec:
                r["lossless"] = bool(rec.shape == vin[q].shape and (rec == vin[q]).all())
            rows.append(r)
            print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()})
                  + f" ({time.time() - t_all:.0f} s)", flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
