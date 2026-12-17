"""Continuous decoding of a stream that switches between the inter lattice and the inter octree (ANA-0024, checks A
and B of the 2026-12-17 review).

A run of consecutive scans is encoded frame by frame with a forced coder pattern (L = the inter lattice, F4 by default;
O = the inter octree, AnyPcc + cone 512 + previous-scan prior, EXP-0203). Every frame's reference is the previous
frame's *reconstruction* in the form both coders give back: its occupied voxels at the same posQ, in lexicographic
order (R(i-1); the lattice runs with prev_dedup, the octree's cue already re-voxelises the reference at this posQ).

The octree's side information is written in front of its stream and the model's inputs are built from the dequantised
values on both sides (check B, pcc.anypcc.side: its first byte has bit 7 set, never b"L" - the first byte of a lattice
stream - so a frame says which coder it is without another byte). The rendering prior's previous side state (motion,
cones) is the previous frame's dequantised header, lattice or octree (both quantise them the same way).

A separate process then decodes the frame files in order from their bytes and its own past reconstructions only, and
compares each frame's voxel set with the original's (read only for the comparison).

  source env/activate.sh
  python scripts/analysis/seq_switch_test.py both --start 1000 --n 8 --posq 32 --pattern LLOOLOLL \\
      --out outputs/runs/ANA-0024/seq_switch_q32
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
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/lattice", "scripts/anypcc", "third_party/AnyPcc/src"):
    sys.path.insert(0, str(ROOT / p))

OFF = 131072.0
K = 64


def voxset(xyz: np.ndarray, posq: float) -> np.ndarray:
    return np.unique(np.round((xyz * 1000.0 + OFF) / posq).astype(np.int64), axis=0)


def centres(v: np.ndarray, posq: float) -> np.ndarray:
    return (v.astype(np.float64) * posq - OFF) / 1000.0


def octree_coder(weights: str, cone_max_mm: float = 512.0):
    from coder.coder_intra import AnyPcc_CoderIntra
    from real_cone import CKPT, ConeTarget
    from pcc.models.context.prev import N_FEAT as PREV_FEAT
    sd = torch.load(ROOT / weights, map_location="cpu")
    coder = AnyPcc_CoderIntra(model_path=str(CKPT), device="cuda:0", channels=64, kernel_size=5, posQ=1,
                              preprocess_scale=1.0, preprocess_shift=0.0, is_data_pre_quantized=True)
    coder.model.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("cone_mlp.", "prev_mlp."))})
    hidden = sd["cone_mlp.0.weight"].shape[0]

    def mlp(d_in, prefix):
        net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                            nn.Linear(hidden, 64))
        net.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)})
        return net.cuda().eval()

    wrap = ConeTarget(coder.model.target_resnet, mlp(18, "cone_mlp."), max_node_mm=cone_max_mm,
                      prev_mlp=mlp(2 * PREV_FEAT, "prev_mlp."), prev="both").cuda()
    coder.model.target_resnet = wrap
    coder.model.eval()
    coder._model_path = None                 # never reload the upstream weights inside compress()
    return coder, wrap


# ------------------------------------------------------------------------------------------------ the lattice side
def lattice_model(run: str):
    from train_lattice import load_config, load_fb_base, make_model
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    assert kw.get("temporal"), "an inter lattice model"
    kw = dict(kw, prev_dedup=True)            # the reference: the previous reconstruction's voxel set (ANA-0024)
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    return model, kw, fb


def lattice_side_state(stream: bytes) -> dict:
    """The motion and cones a lattice frame carries, dequantised (the next octree frame's rendering prior)."""
    from pcc.lattice.codec import Q_A, Q_C
    h0 = 5 if stream[:4] == b"LATR" else 4
    _, Kl = struct.unpack_from("<HB", stream, h0)
    off = h0 + 3
    counts = np.array(struct.unpack_from(f"<{Kl}H", stream, off))
    off += 2 * Kl
    arrs = []
    for _ in range(3):
        arrs.append(np.frombuffer(stream, dtype="<i2", count=Kl, offset=off).astype(np.float64))
        off += 2 * Kl
    (sc,) = struct.unpack_from("<B", stream, off)
    off += 1
    m = np.frombuffer(stream, dtype=np.float32, count=6, offset=off).astype(np.float64)
    a, c = np.full(K, np.nan), np.full(K, np.nan)
    has = counts > 0
    a[:Kl] = np.where(has, arrs[1] * (Q_A * 2 ** (sc & 15)), np.nan)
    c[:Kl] = np.where(has, arrs[2] * (Q_C * 2 ** (sc >> 4)), np.nan)
    return dict(m=m, a=a, c=c, valid=bool(Kl == K and has.all()))


# --------------------------------------------------------------------------------------------------------- run
def encode(a):
    from pcc.data import lidar
    from pcc.lattice import codec
    from pcc.anypcc.side import model_sensor, side_decode, side_encode
    from pcc.lattice.data import LatticeFrames, collate, rel_pose, sensor_for
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    seq_dir = ROOT / "data/semantickitti/sequences" / a.seq / "velodyne"
    files = [str(seq_dir / f"{i:06d}.bin") for i in range(a.start, a.start + a.n)]
    model, kw, fb = lattice_model(a.lattice)
    coder, wrap = octree_coder(a.octree)
    wrap.posq = float(a.posq)
    ref, prev_side, meta = None, None, []
    for t, (f, mode) in enumerate(zip(files, a.pattern)):
        xyz = lidar.read_points(f).astype(np.float64)
        T = rel_pose(f) if t > 0 else None            # ground-truth poses on 08 (the ICP estimate elsewhere)
        t0 = time.time()
        if mode == "L":
            b = collate([LatticeFrames([f], temporal=True)[0]])
            if ref is None:                            # the first frame of the run: no reference
                b["pp"], b["fid_pp"] = b["pp"][:0], b["fid_pp"][:0]
            else:                                      # the reference: the previous reconstruction
                b["pp"] = torch.from_numpy(centres(ref, a.posq))
                b["fid_pp"] = torch.zeros(len(ref), dtype=torch.int64)
                b["T"] = torch.from_numpy(np.asarray(T, dtype=np.float64))[None]
            stream, st = codec.encode(model, kw, b, float(a.posq), fb, lead=a.lead, device=a.device)
            payload, side_b = stream, st["header_bytes"]
            side_state = lattice_side_state(stream)
            rec_n = len(np.unique(np.round((b["p"].numpy() * 1000.0 + OFF) / a.posq).astype(np.int64), axis=0))
        else:
            h = side_encode(sensor_for(f, 0.0), T if ref is not None else None)
            side, Tq, hl = side_decode(h)
            assert hl == len(h)
            wrap.sensor = model_sensor(side, Tq, ref, prev_side, a.posq)
            bs, _ = coder.compress(voxset(xyz, a.posq).astype(np.float32), return_metadata=True)
            payload, side_b = h + bs, len(h)
            side_state = side
            rec_n = None
        (out / f"frame_{t:03d}.bin").write_bytes(payload)
        meta.append(dict(t=t, file=f, mode=mode, bytes=len(payload), side_bytes=side_b, n=len(xyz),
                         bpp=8.0 * len(payload) / len(xyz), enc_s=round(time.time() - t0, 2),
                         ref_voxels=0 if ref is None else len(ref)))
        print(json.dumps(meta[-1]), flush=True)
        ref = voxset(xyz, a.posq)                      # what the decoder reconstructs (checked by decode)
        assert rec_n is None or rec_n == len(ref), "the lattice frame's points are not the scan's points"
        prev_side = side_state
    (out / "meta.json").write_text(json.dumps(dict(posq=a.posq, lattice=a.lattice, octree=a.octree, seq=a.seq,
                                                   start=a.start, lead=a.lead, device=a.device, frames=meta), indent=1))


def decode(a):
    from pcc.anypcc.side import model_sensor, side_decode
    from pcc.data import lidar
    from pcc.lattice import codec
    out = ROOT / a.out
    meta = json.loads((out / "meta.json").read_text())
    posq = float(meta["posq"])
    model, kw, fb = lattice_model(meta["lattice"])
    coder, wrap = octree_coder(meta["octree"])
    wrap.posq = posq
    ref, prev_side, all_same, rows = None, None, True, []
    for t in range(len(meta["frames"])):
        payload = (out / f"frame_{t:03d}.bin").read_bytes()
        t0 = time.time()
        if payload[:1] == b"L":
            vox, _ = codec.decode(model, kw, payload, fb, lead=meta["lead"], device=meta["device"], prev_vox=ref)
            rec = np.unique(np.asarray(vox, dtype=np.int64), axis=0)
            side_state, mode = lattice_side_state(payload), "L"
        else:
            side, Tq, hl = side_decode(payload)
            wrap.sensor = model_sensor(side, Tq, ref, prev_side, posq)
            xyz, _ = coder.decompress(payload[hl:])
            rec = np.unique(np.round(np.asarray(xyz, dtype=np.float64)).astype(np.int64), axis=0)
            side_state, mode = side, "O"
        dec_s = time.time() - t0
        truth = voxset(lidar.read_points(meta["frames"][t]["file"]).astype(np.float64), posq)   # comparison only
        same = rec.shape == truth.shape and bool((rec == truth).all())
        all_same &= same
        rows.append(dict(t=t, mode=mode, same=same, voxels=len(rec), dec_s=round(dec_s, 2)))
        print(json.dumps(rows[-1]), flush=True)
        ref, prev_side = rec, side_state
    (out / "decode.json").write_text(json.dumps(dict(all_same=all_same, frames=rows), indent=1))
    print("ALL FRAMES IDENTICAL" if all_same else "MISMATCH", flush=True)
    return all_same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["encode", "decode", "both"])
    ap.add_argument("--seq", default="08")
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--posq", type=float, default=32.0)
    ap.add_argument("--pattern", default="LLOOLOLL", help="L / O per frame (repeated to --n)")
    ap.add_argument("--lattice", default="EXP-0229", help="an inter lattice run (F4 by default)")
    ap.add_argument("--octree", default="outputs/runs/EXP-0203/model_final.pt")
    ap.add_argument("--lead", type=int, default=6)
    ap.add_argument("--device", default="cuda", help="the lattice's context / trunk / mixture device")
    ap.add_argument("--out", default="outputs/runs/ANA-0024/seq_switch")
    a = ap.parse_args()
    a.pattern = (a.pattern * a.n)[: a.n]
    assert set(a.pattern) <= {"L", "O"}
    if a.mode in ("encode", "both"):
        encode(a)
    if a.mode == "decode":
        sys.exit(0 if decode(a) else 1)
    if a.mode == "both":                              # a separate process: the frame files and the models only
        subprocess.run([sys.executable, __file__, "decode", "--out", a.out], check=True)


if __name__ == "__main__":
    main()
