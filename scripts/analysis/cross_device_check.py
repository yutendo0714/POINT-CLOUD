"""Does a lattice stream decode in another computing environment? (2026-12-22, a practical limit of learned entropy coders
with floating-point probabilities: FastPCC, arXiv 2603.25260, shows decodes that fail across GPUs.) Encode in one process,
decode in another, each on its own device / CPU kernel set:

  python scripts/analysis/cross_device_check.py enc --device cuda --stream S.bin
  ATEN_CPU_CAPABILITY=default python scripts/analysis/cross_device_check.py dec --device cpu --stream S.bin

The frame's top L lasers (the hybrid lattice part's form, smaller than a whole scan), the final real bytes' settings (the
encoder's choices, the edge escape, the compact header, lead 6). The decode compares the voxel set with the input.
2026-12-22 first result (CPU only, 0258, 08 / 002000, L 16, posQ 16): AVX2 and non-AVX (ATEN_CPU_CAPABILITY=default)
encode the same bytes, and the AVX2 stream decodes losslessly on the non-AVX path.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/lattice", "scripts/anypcc", "scripts/analysis"):
    sys.path.insert(0, str(ROOT / p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["enc", "dec"])
    ap.add_argument("--run", default="EXP-0258")
    ap.add_argument("--frame", default="08/002000")
    ap.add_argument("--posq", type=float, default=16.0)
    ap.add_argument("--lasers", type=int, default=16, help="the top L lasers (64 = the whole scan)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stream", required=True)
    a = ap.parse_args()
    from hybrid_codec import subset
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from train_lattice import load_config, load_fb_base, make_model
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    kw = dict(kw, lat_edge=True, hdr_table="kitti_hdl64_h026")
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    seq, fr = a.frame.split("/")
    f = str(ROOT / f"data/semantickitti/sequences/{seq}/velodyne/{fr}.bin")
    b = collate([LatticeFrames([f], h_off=float(kw.get("h_off", 0.0)))[0]])
    bt = subset(b, b["laser"] < a.lasers) if a.lasers < 64 else b
    env = f"{a.device}, CPU kernels {torch.backends.cpu.get_cpu_capability()}"
    if a.device.startswith("cuda"):
        env += f", {torch.cuda.get_device_name(0)}"
    t0 = time.time()
    if a.mode == "enc":
        s, se = codec.encode(model, kw, bt, a.posq, fb, free=True, lead=6, device=a.device)
        Path(a.stream).write_bytes(s)
        print(f"encoded ({env}): {len(bt['p'])} points, {len(s)} bytes, {time.time() - t0:.1f} s", flush=True)
        return
    s = Path(a.stream).read_bytes()
    try:
        vox, sd = codec.decode(model, kw, s, fb, lead=6, device=a.device)
    except Exception as e:                                   # a failed decode is a result here
        print(f"decode FAILED ({env}): {type(e).__name__}: {str(e)[:200]}", flush=True)
        return
    vin = np.unique(np.round((bt["p"].numpy() * 1000.0 + 131072.0) / a.posq).astype(np.int64), axis=0)
    vout = np.unique(np.asarray(vox, dtype=np.int64), axis=0)
    ok = vin.shape == vout.shape and bool((vin == vout).all())
    print(f"decoded ({env}): {'LOSSLESS' if ok else f'MISMATCH ({len(vin)} vs {len(vout)} voxels)'}, "
          f"{time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
