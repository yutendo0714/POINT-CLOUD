"""nuScenes continuous stream (2026-12-22; the review of 2026-12-22 section 4.1, ANA-0029): the inter lattice (0243)
coding every LIDAR_TOP sweep of short val segments in order - keyframes and the sweeps between them, 20 Hz - with the
decoder's state carried from sweep to sweep, and decoded by a separate process from the frame files alone.

The keyframe evaluation (EXP-0196-0201, real_codec.py --mask-prev) assumed the decoder holds the previous sweep: its
points (as the raw previous sweep at the same posQ) and its return masks (previous_masks: from the raw previous sweep,
with this keyframe's motion standing in for the previous sweep's, which is not cached). Here, as a 20 Hz stream would:
  * every sweep is fitted by the encoder itself (fit_mirrored_sensor: motion and cones; equal to the cache on keyframes);
  * the reference of sweep t is sweep t-1's reconstruction (its occupied voxels at the run's posQ, canonical order) and
    the relative pose of the ego poses (sent as 6 float32 by the codec);
  * the masks of sweep t-1 are the ones its own stream carried (the encoder's stats["masks"] / the decoder's);
  * a keyframe of the stream (frame 0 and --restart) is coded without a reference (LATN); each frame file starts with
    one byte (1 key, 0 predicted), counted.
The decoder (a separate process: meta.json and the frame files) keeps its own reconstructions and masks; the original
sweeps are read only to compare. --from k: a resume at a stream keyframe. For the dataset's keyframes in the segments
the keyframe evaluation's bytes (the cached fit, previous_masks, the raw previous sweep) are computed too.

Segments (fixed before the run, from the val ego poses): the first val scene's first sweeps ("start"); the first run of
--n consecutive sweeps all below 0.5 m/s ("stopped"); the first run all above 8 m/s ("fast") - these two past each
scene's first --n sweeps.

  python scripts/analysis/nusc_stream_test.py both --segment start --posq 16 --out outputs/runs/ANA-0029/nusc_stream_start_q16
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
OFF_MM = 131072.0
M_MIR = np.diag([1.0, -1.0, 1.0, 1.0])


def voxset(xyz: np.ndarray, q: float) -> np.ndarray:
    return np.unique(np.round((xyz * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)


def centres(v: np.ndarray, q: float) -> np.ndarray:
    return (v.astype(np.float64) * q - OFF_MM) / 1000.0


def stamp(path: str) -> int:
    return int(Path(path).name.split("__")[-1].split(".")[0])


def chains():
    """val LIDAR_TOP scans as forward chains (scene order by the dataset's prev links), with speeds (m/s)."""
    from pcc.data import nuscenes
    root = ROOT / "data/nuscenes"
    P = nuscenes.lidar_poses(root)
    files = [str(x) for x in P["files"].tolist()]
    val = {"/".join(Path(f).parts[-3:]) for f in nuscenes.split_files(root, "val", keyframes_only=False)}
    nxt = {}
    for i, j in enumerate(P["prev"].tolist()):
        if j >= 0:
            nxt[int(j)] = i
    heads = [i for i in range(len(files)) if P["prev"][i] < 0 and files[i] in val]
    out = []
    for h in sorted(heads, key=lambda i: stamp(files[i])):
        ch = [h]
        while ch[-1] in nxt:
            ch.append(nxt[ch[-1]])
        sp = [0.0] + [float(np.linalg.norm(P["G"][b][:3, 3] - P["G"][a][:3, 3])) / max((stamp(files[b]) - stamp(files[a])) * 1e-6, 1e-3)
                      for a, b in zip(ch[:-1], ch[1:])]
        out.append(([str(root / files[i]) for i in ch], sp))
    return out


def pick_segment(name: str, n: int) -> list[str]:
    for paths, sp in chains():
        if name == "start":
            return paths[:n]
        for s in range(n, len(paths) - n):              # past each scene's start segment (distinct from "start")
            w = sp[s:s + n]
            if name == "stopped" and max(w) < 0.5:
                return paths[s:s + n]
            if name == "fast" and min(w) > 8.0:
                return paths[s:s + n]
    raise RuntimeError(f"no {name} segment")


def lattice_model(run: str, kw_json: str):
    from train_lattice import load_config, load_fb_base, make_model
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    kw = dict(kw, **json.loads(kw_json))
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / run / "ckpt_final.pt", map_location="cpu")["model"])
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    return model.eval(), kw, fb


def stream_batch(path: str, ref: np.ndarray | None, q: float):
    """The mirrored batch of a sweep with the encoder's own fit, its reference = the previous reconstruction."""
    from pcc.data import nuscenes
    from pcc.lattice.data import collate
    from pcc.lattice.data_nuscenes import N_RINGS, fit_mirrored_sensor, frame_inputs
    sen = fit_mirrored_sensor(path)
    d = frame_inputs(path, sensor=sen)
    m, a, c = sen
    th0F = np.zeros(N_RINGS)
    for k in range(N_RINGS):
        sel = np.where(d["laser"] == k)[0]
        if len(sel):
            th0F[k] = d["th0"][sel[0]]
    if ref is None:
        pp, T = np.zeros((0, 3)), np.eye(4)
    else:
        _, T = nuscenes.prev_sweep(path)
        pp, T = centres(ref, q), M_MIR @ T @ M_MIR
    d.update(pp=pp, T=T, mF=m, ca=np.nan_to_num(a[:N_RINGS]), cc=np.nan_to_num(c[:N_RINGS]), th0F=th0F)
    return collate([{k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in d.items()}])


def keyframe_eval_bytes(model, kw, fb, path: str, q: float, lead) -> int | None:
    """The keyframe evaluation's bytes (as real_codec.py --mask-prev --free): cached fit, raw previous sweep,
    previous_masks."""
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.data_nuscenes import NuScenesLatticeFrames, previous_masks
    ds = NuScenesLatticeFrames([path], temporal=True)
    if len(ds) == 0:
        return None
    b = collate([ds[0]])
    stream, _ = codec.encode(model, kw, b, q, fb, free=True, lead=lead, prev_masks=previous_masks(path))
    return len(stream)


def encode(a):
    from pcc.lattice import codec
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    files = pick_segment(a.segment, a.n)
    model, kw, fb = lattice_model(a.lattice, a.kw)
    q = float(a.posq)
    keys = {0} | set(a.restart)
    ref, masks, meta = None, None, []
    for t, f in enumerate(files):
        key = t in keys
        b = stream_batch(f, None if key else ref, q)
        t0 = time.time()
        body, st = codec.encode(model, kw, b, q, fb, free=True, lead=a.lead, prev_masks=None if key else masks)
        payload = bytes([1 if key else 0]) + body
        (out / f"frame_{t:03d}.bin").write_bytes(payload)
        n = int(len(b["p"]))
        info = dict(t=t, file=str(Path(f).relative_to(ROOT / "data/nuscenes")), keyframe_of_dataset=f.split("/")[-3] == "samples",
                    key=key, n=n, bytes=len(payload), bpp=8.0 * len(payload) / n, latm=bool(st.get("latm")),
                    enc_s=round(time.time() - t0, 2))
        if a.keyframe_eval and info["keyframe_of_dataset"] and not key:
            kb = keyframe_eval_bytes(model, kw, fb, f, q, a.lead)
            if kb is not None:
                info.update(keyframe_eval_bytes=kb + 1, keyframe_eval_bpp=8.0 * (kb + 1) / n)
        meta.append(info)
        print(json.dumps(info), flush=True)
        ref = voxset(b["p"].numpy(), q)                    # what the decoder reconstructs (checked by decode)
        masks = st["masks"]
        np.savez(out / f"enc_masks_{t:03d}.npz", f0=np.asarray(masks["f0"]),
                 **{f"u{k}": np.asarray(u) for k, u in enumerate(masks["u"])})
    (out / "meta.json").write_text(json.dumps(dict(posq=q, lattice=a.lattice, kw=a.kw, lead=a.lead, segment=a.segment,
                                                   restart=sorted(keys), frames=meta), indent=1))


def decode(a):
    from pcc.lattice import codec
    out = ROOT / a.out
    meta = json.loads((out / "meta.json").read_text())
    model, kw, fb = lattice_model(meta["lattice"], meta["kw"])
    q = float(meta["posq"])
    ref, masks, ok_all, rows = None, None, True, []
    for t, fr in enumerate(meta["frames"]):
        payload = (out / f"frame_{t:03d}.bin").read_bytes()
        key = payload[0] == 1
        if t < a.start_from:
            continue
        if t == a.start_from and not key:
            raise SystemExit(f"frame {t} is not a stream keyframe: cannot resume there")
        t0 = time.time()
        vox, sd = codec.decode(model, kw, payload[1:], fb, lead=meta["lead"], prev_vox=None if key else ref,
                               prev_masks=None if key else masks)
        dec_s = time.time() - t0
        rec = np.unique(vox, axis=0)
        # the comparison only: the original sweep (mirrored) and the encoder's masks
        from pcc.data import nuscenes
        xyz = nuscenes.read_scan(str(ROOT / "data/nuscenes" / fr["file"]))[0].copy()
        xyz[:, 1] = -xyz[:, 1]
        same = bool(np.array_equal(rec, voxset(xyz, q)))
        em = np.load(out / f"enc_masks_{t:03d}.npz")
        dm = sd["masks"]
        same_m = bool(np.array_equal(np.asarray(dm["f0"]), em["f0"])
                      and all(np.array_equal(np.asarray(u), em[f"u{k}"]) for k, u in enumerate(dm["u"])))
        ok_all &= same and same_m
        rows.append(dict(t=t, key=key, voxels_equal=same, masks_equal=same_m, dec_s=round(dec_s, 2)))
        print(json.dumps(rows[-1]), flush=True)
        ref, masks = rec, dm
    tag = f"_from{a.start_from}" if a.start_from else ""
    (out / f"decode{tag}.json").write_text(json.dumps(dict(all_equal=ok_all, frames=rows), indent=1))
    print("ALL FRAMES IDENTICAL" if ok_all else "MISMATCH")
    if not ok_all:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["encode", "decode", "both", "segments"])
    ap.add_argument("--segment", choices=["start", "stopped", "fast"], default="start")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--restart", type=int, nargs="*", default=[5], help="stream keyframes besides frame 0")
    ap.add_argument("--posq", type=float, default=16.0)
    ap.add_argument("--lattice", default="EXP-0243")
    ap.add_argument("--kw", default='{"lat_edge":true,"hdr_table":"nusc_hdl32"}')
    ap.add_argument("--lead", type=int, default=None)
    ap.add_argument("--keyframe-eval", action="store_true", help="also the keyframe evaluation's bytes")
    ap.add_argument("--from", dest="start_from", type=int, default=0)
    ap.add_argument("--out", default="outputs/runs/ANA-0029/nusc_stream")
    a = ap.parse_args()
    if a.what == "segments":
        for s in ["start", "stopped", "fast"]:
            fs = pick_segment(s, a.n)
            print(s, [str(Path(f).relative_to(ROOT / "data/nuscenes")) for f in fs])
        return
    if a.what in ("encode", "both"):
        encode(a)
    if a.what in ("decode", "both"):
        if a.what == "both":                                 # the decoder in its own process
            cmd = [sys.executable, __file__, "decode", "--out", a.out]
            r = subprocess.run(cmd)
            if r.returncode:
                raise SystemExit(r.returncode)
            for k in a.restart:
                r = subprocess.run(cmd + ["--from", str(k)])
                if r.returncode:
                    raise SystemExit(r.returncode)
        else:
            decode(a)


if __name__ == "__main__":
    main()
