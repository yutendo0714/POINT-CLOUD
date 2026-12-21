"""Continuous decoding of the current system's streams (2026-12-21; the review of 12-21 section 4.2, ANA-0026) - the
successor of seq_switch_test.py (EXP-0229 / 0203, 2026-12-18) for the round-1220 configurations.

A run of consecutive scans is encoded frame by frame with a forced coder pattern:
  L  the inter lattice alone (F4 by default: 0260 - tiles, messages, emitter offsets - with the settings of the final
     real bytes: the encoder's choices, lat_edge, the compact header; the reference as an occupied-voxel set);
  O  the inter octree alone (0203: AnyPcc + cone + the previous scan; its side information written in front);
  H  the hybrid HYB1 with 16 sectors (HB-200's file-azimuth sectors; the splits from the dev choice file where the frame
     has one, else a fixed pattern with octree-only, lattice-only and mixed sectors): rows re-based, turned lasers listed;
  h  the hybrid HYB1 with one split L (--one-l).
Every frame's reference is the previous frame's reconstruction (its voxel set at the run's posQ), whichever coder made
it; a keyframe (frame 0 and --keyframes) is coded without one. Each frame file starts with one byte (0 predicted,
1 keyframe) - the system's frame header, counted in the bytes.

The decoder (a separate process) reads only the model weights, the public settings in meta.json (posQ, the models, the
codec options) and the frame files; it keeps its own reconstructions as the references and compares each frame's voxel
set with the original scan's (read only for the comparison). --from k decodes from frame k on (a resume at a keyframe).

  source env/activate.sh
  python scripts/analysis/seq_switch_test2.py both --seq 08 --start 476 --pattern LLOLHOOhHL --keyframes 6 \\
      --posq 32 --out outputs/runs/ANA-0026/seqsw_08_q32
  python scripts/analysis/seq_switch_test2.py decode --from 6 --out outputs/runs/ANA-0026/seqsw_08_q32
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/lattice", "scripts/anypcc", "scripts/analysis", "third_party/AnyPcc/src"):
    sys.path.insert(0, str(ROOT / p))

OFF = 131072.0
K64 = 64
CHOICE = ROOT / "outputs/runs/ANA-HB199/sec_choice_EXP-0254_s20_lam45_fr300.json"
FIXED_LS = [0, 0, 24, 24, 32, 32, 32, 40, 40, 40, 64, 64, 28, 28, 20, 0]     # octree-only, lattice-only, mixed
N_SEC = 16


def voxset(xyz: np.ndarray, posq: float) -> np.ndarray:
    return np.unique(np.round((np.asarray(xyz, dtype=np.float64) * 1000.0 + OFF) / posq).astype(np.int64), axis=0)


def centres(v: np.ndarray, posq: float) -> np.ndarray:
    return (v.astype(np.float64) * posq - OFF) / 1000.0


def lattice_model(run: str, kw_json: str | None):
    from train_lattice import load_config, load_fb_base, make_model
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    assert kw.get("temporal"), "an inter lattice model"
    kw = dict(kw, **(json.loads(kw_json) if kw_json else {}), prev_dedup=True)
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    return model, kw, fb


def header_side(stream: bytes, kw: dict) -> tuple[dict, np.ndarray | None]:
    """The side state and the relative pose a lattice stream's header carries, dequantised as codec.decode does (the
    same FrameState), without decoding the payload -> (dict(K, n, a, c, m), T or None)."""
    from pcc.lattice import codec
    assert stream[:4] in (b"LAT2", b"LAT3"), stream[:4]
    posq, K = struct.unpack_from("<HB", stream, 4)
    off = 7
    if K & 0x80:
        K &= 0x7F
        tid = stream[off]
        counts, arrs, off = codec.read_compact_side(stream, off + 1, K, tid)
    else:
        counts = list(struct.unpack_from(f"<{K}H", stream, off))
        off += 2 * K
        arrs = []
        for _ in range(3):
            arrs.append(np.frombuffer(stream, dtype="<i2", count=K, offset=off).astype(np.int16))
            off += 2 * K
    (sc_,) = struct.unpack_from("<B", stream, off)
    off += 1
    m = np.frombuffer(stream, dtype=np.float32, count=6, offset=off).astype(np.float64)
    off += 24
    Tq = None
    if kw.get("temporal"):
        Tq = codec.pose_from_side(np.frombuffer(stream, dtype=np.float32, count=6, offset=off))
    st = codec.FrameState(posq, counts, arrs[0], arrs[1], arrs[2], m, [np.zeros(int(c), np.int64) for c in counts],
                          side_scale=(sc_ & 15, sc_ >> 4), h_off=float(kw.get("h_off", 0.0)))
    return dict(K=K, n=np.asarray(counts), a=st.a.copy(), c=st.c.copy(), m=st.m.copy()), Tq


def norm_side(side: dict) -> dict:
    """A lattice frame's side state in the octree side information's form (64 cones, NaN = missing; valid only with
    all 64 lasers), for the next octree frame's rendering cue."""
    if "valid" in side and "n" not in side:
        return side
    K = int(side["K"])
    a, c = np.full(K64, np.nan), np.full(K64, np.nan)
    has = np.asarray(side["n"]) > 0
    a[:K] = np.where(has, side["a"][:K], np.nan)
    c[:K] = np.where(has, side["c"][:K], np.nan)
    return dict(m=np.asarray(side["m"], dtype=np.float64), a=a, c=c, valid=bool(K == K64 and has.all()))


def splits_for(f: str, mode: str, q: float, one_l: int) -> list[int]:
    if mode == "h":
        return [int(one_l)] * N_SEC
    if CHOICE.exists():
        ch = json.loads(CHOICE.read_text())
        if f in ch and f"{q:g}_{N_SEC}" in ch[f]:
            return [int(x) for x in ch[f][f"{q:g}_{N_SEC}"]["Ls"]]
    return list(FIXED_LS)


def encode(a):
    from hybrid_codec import MAGIC, octree_coder, rebase_rows, side_sensor, subset, turn_bytes, turned
    from pcc.anypcc.side import model_sensor, side_decode, side_encode
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate, rel_pose, sensor_for
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    seq_dir = ROOT / "data/semantickitti/sequences" / a.seq / "velodyne"
    files = [str(seq_dir / f"{i:06d}.bin") for i in range(a.start, a.start + len(a.pattern))]
    model, kw, fb = lattice_model(a.lattice, a.kw)
    coder, wrap, _ = octree_coder(a.octree, 512.0, "both")
    q = float(a.posq)
    wrap.posq = q
    keys = {0} | set(a.keyframes)
    ref, prev_side, meta = None, None, []
    for t, (f, mode) in enumerate(zip(files, a.pattern)):
        key = t in keys
        ref_use = None if key else ref
        b = collate([LatticeFrames([f], temporal=True, h_off=float(kw.get("h_off", 0.0)))[0]])
        xyz = b["p"].numpy()
        laser = b["laser"].numpy()
        K = int(laser.max()) + 1
        T = rel_pose(f)
        if ref_use is None:
            b["pp"], b["fid_pp"] = b["pp"][:0], b["fid_pp"][:0]
        else:
            b["pp"] = torch.from_numpy(centres(ref_use, q))
            b["fid_pp"] = torch.zeros(len(ref_use), dtype=torch.int64)
            b["T"] = torch.from_numpy(np.asarray(T, dtype=np.float64))[None]
        t0 = time.time()
        info = dict(t=t, file=f, mode=mode, key=key, K=K, n=int(len(xyz)), ref_voxels=0 if ref_use is None else len(ref_use))
        if mode == "L":
            body, st = codec.encode(model, kw, b, q, fb, free=True, lead=a.lead, device=a.device)
            side_state = norm_side(header_side(body, kw)[0])
        elif mode == "O":
            h = side_encode(sensor_for(f, 0.0), T if ref_use is not None else None)
            side, Tq, hl = side_decode(h)
            assert hl == len(h)
            wrap.sensor = model_sensor(side, Tq, ref_use, prev_side, q)
            bs, _ = coder.compress(voxset(xyz, q).astype(np.float32), return_metadata=True)
            body = h + bs
            side_state = side
        else:                                              # H / h: HYB1
            Ls = splits_for(f, mode, q, a.one_l)
            idx = [np.where(laser == k)[0] for k in range(K)]
            side_all = {k_: np.array([b[k_].numpy()[ix[0]] for ix in idx]) for k_ in ("th0", "a", "c")}
            if mode == "H":
                bins = np.clip(((np.arctan2(xyz[:, 1], xyz[:, 0]) + np.pi) / (2 * np.pi) * 32).astype(np.int64), 0, 31)
                keep = torch.from_numpy(laser < np.asarray(Ls)[bins // (32 // N_SEC)])
                bt, side_l, turn = rebase_rows(subset(b, keep), side_all)
                L_byte, tb = 255, turn_bytes(turn)
            else:
                keep = torch.from_numpy(laser < int(a.one_l))
                bt, side_l, turn, L_byte, tb = subset(b, keep), side_all, [], int(a.one_l), b""
            with turned(turn):
                s_lat, _ = codec.encode(model, kw, bt, q, fb, free=True, lead=a.lead, device=a.device, side_all=side_l)
            side_h, Tq = header_side(s_lat, kw)
            inter = dict(T=Tq, ref=ref_use, prev_side=prev_side, posq=q) if ref_use is not None else None
            wrap.sensor = side_sensor(side_h, inter)
            v_o = voxset(xyz[~keep.numpy()], q)
            s_oct, _ = coder.compress(v_o.astype(np.float32), return_metadata=True)
            body = MAGIC + struct.pack("<BI", L_byte, len(s_lat)) + tb + s_lat + s_oct
            side_state = norm_side(side_h)
            info.update(Ls=Ls, turned=list(turn), lat_bytes=len(s_lat), oct_bytes=len(s_oct))
        payload = struct.pack("<B", 1 if key else 0) + body
        (out / f"frame_{t:03d}.bin").write_bytes(payload)
        info.update(bytes=len(payload), bpp=8.0 * len(payload) / len(xyz), enc_s=round(time.time() - t0, 2))
        meta.append(info)
        print(json.dumps({k: v for k, v in info.items() if k != "Ls"}), flush=True)
        ref = voxset(xyz, q)                               # what the decoder reconstructs (checked by decode)
        prev_side = side_state
    (out / "meta.json").write_text(json.dumps(dict(posq=q, lattice=a.lattice, kw=a.kw, octree=a.octree, lead=a.lead,
                                                   device=a.device, seq=a.seq, start=a.start, pattern=a.pattern,
                                                   keyframes=sorted(keys), frames=meta), indent=1))


def decode(a):
    from hybrid_codec import MAGIC, octree_coder, parse_turn, side_sensor, turned
    from pcc.anypcc.side import model_sensor, side_decode
    from pcc.lattice import codec
    out = ROOT / a.out
    meta = json.loads((out / "meta.json").read_text())                 # the public settings
    q = float(meta["posq"])
    model, kw, fb = lattice_model(meta["lattice"], meta["kw"])
    coder, wrap, _ = octree_coder(meta["octree"], 512.0, "both")
    wrap.posq = q
    ref, prev_side, all_same, rows = None, None, True, []
    for t in range(a.from_, len(meta["frames"])):
        payload = (out / f"frame_{t:03d}.bin").read_bytes()
        key, body = payload[0] == 1, payload[1:]
        assert key or t > a.from_, f"frame {t} is not a keyframe: no resume here"
        ref_use = None if key else ref
        t0 = time.time()
        if body[:4] in (b"LAT2", b"LAT3"):
            vox, sd = codec.decode(model, kw, body, fb, lead=meta["lead"], device=meta["device"], prev_vox=ref_use)
            rec = np.unique(np.asarray(vox, dtype=np.int64), axis=0)
            side_state, mode = norm_side(sd["side"]), "L"
        elif body[:4] == MAGIC:
            L_byte, n_lat = struct.unpack_from("<BI", body, 4)
            off, turn = 9, []
            if L_byte == 255:
                turn, off = parse_turn(body, off)
            s_lat, s_oct = body[off:off + n_lat], body[off + n_lat:]
            with turned(turn):
                vox_l, sd = codec.decode(model, kw, s_lat, fb, lead=meta["lead"], device=meta["device"], prev_vox=ref_use)
            inter = dict(T=sd["T"], ref=ref_use, prev_side=prev_side, posq=q) if ref_use is not None else None
            wrap.sensor = side_sensor(sd["side"], inter)
            xo, _ = coder.decompress(s_oct)
            v_o = np.unique(np.round(np.asarray(xo, dtype=np.float64)).astype(np.int64), axis=0)
            rec = np.unique(np.concatenate([np.asarray(vox_l, dtype=np.int64), v_o]), axis=0)
            side_state, mode = norm_side(sd["side"]), "H" if L_byte == 255 else "h"
        else:
            side, Tq, hl = side_decode(body)
            wrap.sensor = model_sensor(side, Tq, ref_use, prev_side, q)
            xo, _ = coder.decompress(body[hl:])
            rec = np.unique(np.round(np.asarray(xo, dtype=np.float64)).astype(np.int64), axis=0)
            side_state, mode = side, "O"
        dec_s = time.time() - t0
        from pcc.lattice.sensor import read_lattice
        truth = voxset(read_lattice(meta["frames"][t]["file"])[0], q)         # the comparison only
        same = rec.shape == truth.shape and bool((rec == truth).all())
        all_same &= same
        rows.append(dict(t=t, mode=mode, key=key, same=same, voxels=len(rec), dec_s=round(dec_s, 2)))
        print(json.dumps(rows[-1]), flush=True)
        ref, prev_side = rec, side_state
    name = "decode.json" if a.from_ == 0 else f"decode_from{a.from_}.json"
    (out / name).write_text(json.dumps(dict(all_same=all_same, start=a.from_, frames=rows), indent=1))
    print("ALL FRAMES IDENTICAL" if all_same else "MISMATCH", flush=True)
    return all_same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["encode", "decode", "both"])
    ap.add_argument("--seq", default="08")
    ap.add_argument("--start", type=int, default=476)
    ap.add_argument("--pattern", default="LLOLHOOhHL", help="L / O / H / h per frame (all 9 transitions of L, O, H)")
    ap.add_argument("--keyframes", type=int, nargs="*", default=[], help="frames coded without a reference (0 always)")
    ap.add_argument("--posq", type=float, default=32.0)
    ap.add_argument("--lattice", default="EXP-0260")
    ap.add_argument("--kw", default='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}')
    ap.add_argument("--octree", default="outputs/runs/EXP-0203/model_final.pt")
    ap.add_argument("--one-l", type=int, default=28)
    ap.add_argument("--lead", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--from", dest="from_", type=int, default=0, help="decode: start at this frame (a keyframe)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what in ("encode", "both"):
        encode(a)
    if a.what == "decode":
        sys.exit(0 if decode(a) else 1)
    if a.what == "both":                                   # the decoder in its own process
        r = subprocess.run([sys.executable, __file__, "decode", "--out", a.out, "--from", str(a.from_)])
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
