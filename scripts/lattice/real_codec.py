"""EXP-0167: the lattice coder as a real bitstream - encode, decode in a fresh decoder state, check that the decoded
voxel set equals the input's, and compare the bytes with the model's estimate (dev validation frames of seq 08).

  source env/activate.sh
  python scripts/lattice/real_codec.py --run EXP-0161 --posq 64 16 4 --frames 2 --out outputs/runs/EXP-0167/real.json
  # test protocol: the 00-10 model on one frame per test sequence
  python scripts/lattice/real_codec.py --run EXP-0169 --seqs 11 12 --frames 1 --offset 250 --posq 4 8 16 32 64 --out ...
  # HB-144: the encoder's symbol choices (the decoder is the same)
  python scripts/lattice/real_codec.py --run EXP-0169 --seqs 11 --frames 1 --offset 250 --posq 64 --free --out ...
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import load_config, make_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0161")
    ap.add_argument("--posq", type=float, nargs="+", default=[64.0, 16.0, 4.0])
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--seqs", nargs="+", default=["08"], help="sequences; --frames per sequence")
    ap.add_argument("--offset", type=int, default=0, help="first frame index in each sequence")
    ap.add_argument("--out", default=None)
    ap.add_argument("--free", action="store_true", help="the encoder's symbol choices (HB-144; same decoder)")
    ap.add_argument("--sectors", type=int, default=0, help="HB-151: decode S azimuth sectors in parallel (override)")
    ap.add_argument("--lead", type=int, default=None, help="rows-above lead of the wavefront (default WIN = 18)")
    ap.add_argument("--bands", type=int, nargs="*", default=None, help="HB-164: laser band starts (override), e.g. 16 32 48")
    ap.add_argument("--dataset", choices=["kitti", "nuscenes"], default="kitti",
                    help="nuscenes (ADR-0016): --seqs is the split (val / test), --stride over its keyframes")
    ap.add_argument("--device", default=None, help="context / trunk / mixture device (e.g. cuda; decode on the same)")
    ap.add_argument("--kw", default=None,
                    help='JSON overrides of the codec settings (2026-12-18), e.g. \'{"lat_edge": true}\' (HB-176) or '
                         '\'{"head_offsets": 10}\' (HB-175)')
    ap.add_argument("--decode-first", type=int, default=None,
                    help="decode (and check losslessness) only the first N frames of each rate (encode-only after)")
    ap.add_argument("--mask-prev", action="store_true",
                    help="HB-208 (nuScenes): the previous sweep's return masks as the mask's context (LATM where cheaper)")
    args = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{args.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    if args.sectors > 1:
        kw = dict(kw, sectors=args.sectors)
    if args.bands:
        kw = dict(kw, bands=tuple(args.bands))
    if args.kw:
        kw = dict(kw, **json.loads(args.kw))
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = None
    if cfg["model"].get("fb_base"):                        # HB-114: the base model of the neighbour-surprise feature
        from train_lattice import load_fb_base, with_feedback
        fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu")
    files = []
    if args.dataset == "nuscenes":
        from pcc.data import nuscenes
        sp = args.seqs[0]
        files = nuscenes.split_files(ROOT / ("data/nuscenes_test" if sp == "test" else "data/nuscenes"), sp, True,
                                     args.stride)[args.offset:][: args.frames]
    else:
        for sq in args.seqs:
            files += [str(f) for f in sorted((ROOT / "data/semantickitti/sequences" / sq / "velodyne").glob("*.bin"))
                      [args.offset:: args.stride][: args.frames]]
    rows = []
    for q in args.posq:
        for fi, f in enumerate(files):
            if f.endswith(".pcd.bin"):
                from pcc.lattice.data_nuscenes import NuScenesLatticeFrames
                b = collate([NuScenesLatticeFrames([f], temporal=bool(kw.get("temporal")))[0]])   # HB-154: inter
            else:
                b = collate([LatticeFrames([f], temporal=bool(kw.get("temporal")), h_off=float(kw.get("h_off", 0.0)))[0]])
            with torch.no_grad():                                   # the model's estimate on the whole frame
                ctx_e = build_context(b, q, **kw)
                if fb is not None:
                    ctx_e = with_feedback(ctx_e, fb, b, q, kw)
                from train_lattice import with_messages
                est = model(with_messages(ctx_e, model)).double()          # HB-181 (a no-op for other models)
                est_range, est_lat = (x.sum().item() for x in model.last_parts)
            pmk = None
            if args.mask_prev and f.endswith(".pcd.bin"):            # HB-208: the previous sweep's masks
                from pcc.lattice.data_nuscenes import previous_masks
                pmk = previous_masks(f)
            stream, se = codec.encode(model, kw, b, q, fb, free=args.free, lead=args.lead, device=args.device,
                                      prev_masks=pmk)
            if args.decode_first is None or fi < args.decode_first:
                pv = None                              # inter: the previous scan as the decoder has it (same posQ)
                if kw.get("temporal") and len(b["pp"]):
                    pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64)
                vox, sd = codec.decode(model, kw, stream, fb, lead=args.lead, device=args.device, prev_vox=pv,
                                       prev_masks=pmk)
                vin = np.unique(np.round((b["p"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
                vout = np.unique(vox, axis=0)
                lossless = vin.shape == vout.shape and bool((vin == vout).all())
            else:
                sd, lossless = {"dec_s": None}, None
            n = se["n"]
            r = dict(run=args.run, kw=args.kw, sectors=args.sectors, bands=args.bands, lead=args.lead, device=args.device, frame=Path(f).stem, seq=Path(f).parts[-3], posq=q, n=n,
                     lossless=lossless,
                     bpp=8.0 * se["bytes"] / n,
                     lat3=se.get("lat3"), latm=se.get("latm"), escapes=se.get("escapes", 0),
                     header_bpp=8.0 * se["header_bytes"] / n,
                     steps_bpp=se["est_bits"].get("steps", 0.0) / n, range_bpp=se["est_bits"].get("range", 0.0) / n,
                     lateral_bpp=se["est_bits"].get("lateral", 0.0) / n,
                     est_range_bpp=est_range / n, est_lateral_bpp=est_lat / n,
                     wavefront_steps=se["steps"], enc_s=se["enc_s"], dec_s=sd["dec_s"], free=args.free,
                     moved=se.get("moved"), resplit=se.get("resplit"),
                     peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
            rows.append(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
            if args.out:                                           # after every frame (long runs)
                (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
                (ROOT / args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
