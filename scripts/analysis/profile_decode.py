"""Decode-only profile of the lattice coder on the GPU path (ANA-0024, the 2026-12-17 review section 4: the earlier
profile, ANA-0023 section 4, mixed one encode and one decode). One frame is encoded (not profiled); its stream is then
decoded under cProfile, with the CUDA work synchronised at the end of the timing. Prints the decode time, the steps
and the time per step, and the functions with the largest own and cumulative times; writes the .prof file.
Run alone on the GPU (a "-lat" job of the queue).

  python scripts/analysis/profile_decode.py --run EXP-0228 --frame 08/002000 --posq 16 --out outputs/runs/ANA-0024/prof_decode_0228.prof
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0228")
    ap.add_argument("--frame", default="08/002000")
    ap.add_argument("--posq", type=float, default=16.0)
    ap.add_argument("--lead", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeat", type=int, default=2, help="decodes timed (the first also warms the kernels up)")
    ap.add_argument("--max-laser", type=int, default=0, help="test: keep only the lasers below this index")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    seq, stem = a.frame.split("/")
    f = str(ROOT / "data/semantickitti/sequences" / seq / "velodyne" / f"{stem}.bin")
    b = collate([frames_for([f], kw)[0]])
    if a.max_laser:
        keep = b["laser"] < a.max_laser
        b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    q = a.posq
    pv = None
    if kw.get("temporal") and len(b["pp"]):
        pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64)
    stream, se = codec.encode(model, kw, b, q, fb, lead=a.lead, device=a.device)
    times = []
    pr = None
    for r in range(a.repeat):
        if r == a.repeat - 1:
            pr = cProfile.Profile()
            pr.enable()
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        vox, sd = codec.decode(model, kw, stream, fb, lead=a.lead, device=a.device, prev_vox=pv)
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if pr is not None:
            pr.disable()
    vin = np.unique(np.round((b["p"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
    ok = bool(np.array_equal(np.unique(vox, axis=0), vin))
    steps = int(se["steps"])
    res = dict(run=a.run, frame=a.frame, posq=q, device=a.device, n=int(se["n"]), steps=steps, lossless=ok,
               decode_s=times, ms_per_step=1000.0 * times[-1] / max(steps, 1), bpp=8.0 * se["bytes"] / se["n"])
    print(json.dumps(res), flush=True)
    s = io.StringIO()
    st = pstats.Stats(pr, stream=s)
    st.sort_stats("tottime").print_stats(25)
    st.sort_stats("cumulative").print_stats(30)
    print(s.getvalue())
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        pr.dump_stats(str(ROOT / a.out))
        (ROOT / a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
