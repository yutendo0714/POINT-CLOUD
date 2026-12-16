"""AnyPcc (CVPR 2026, github Wangkkklll/AnyPcc, MIT; third_party/AnyPcc, reference code in src) with its official
KITTI checkpoint (trained on SemanticKITTI 00-10, the same split as our test protocol) on our test frames, lossless at
our posQ grid: real bitstreams (bytes from the coder), bpp = bits / input points (as ours and theirs).

Code: the reference implementation (src). AnyPcc-Fast (src_fast) is not lossless with our torch 2.2 / torchsparse build
(20-23 bpp at posQ 16 on 11/000000 and a decoder mismatch; src: 5.30 bpp, lossless; 2026-12-09) - it was tested with
torch 2.4 and torchsparse master. The base layer's coordinates are stored as uint8, so the coordinates must be
non-negative: our offset grid (or a shift to the minimum) decodes losslessly, the sensor-centred grid does not.
Quantisation: our grid, round((mm + 131072) / posQ), with duplicates merged, passed to the coder as pre-quantised
voxels (is_data_pre_quantized, posQ 1). AnyPcc's compress() quantises but does not merge duplicates, and its dyadic
downscaling then adds the same occupancy bit twice (codes >= 256: a device-side assert in the occupancy embedding on
the first frame at posQ 4, 2026-12-09); their KITTI test set is pre-quantised. bpp = bits / input points (before
merging). The first --check frames of each rate are decoded and compared with the voxel set (coder.test).

Weights: AnyPcc.zip on the Hugging Face Hub (dataset wangkkklll/AnyPcc), checkpoint/best_model_UCM_kitti.pt, extracted to
outputs/weights/anypcc/AnyPcc/checkpoint/ (git-ignored). channels 64, kernel 5 (their test scripts).

  python scripts/eval/anypcc_eval.py --exp-id EXP-0170 --seqs test --stride 50 --posq 4 8 16 32 64 --check 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
IMPL = "src_fast" if "--impl=src_fast" in sys.argv else "src"
sys.path.insert(0, str(ROOT / "third_party" / "AnyPcc" / IMPL))
from pcc.data import lidar  # noqa: E402
from pcc.data.lidar import resolve_seqs  # noqa: E402
from pcc.utils.tracking import init_wandb  # noqa: E402

CKPT = ROOT / "outputs" / "weights" / "anypcc" / "AnyPcc" / "checkpoint"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--seqs", nargs="+", default=["test"])
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--frames", type=int, default=0, help="first N frames in total (0 = all)")
    ap.add_argument("--posq", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--ckpt", default="best_model_UCM_kitti.pt")
    ap.add_argument("--check", type=int, default=5, help="decode and compare the first N frames of every rate")
    ap.add_argument("--tag", default="test413")
    ap.add_argument("--impl", default="src", choices=["src", "src_fast"], help="use --impl=src_fast (one token)")
    ap.add_argument("--dataset", choices=["kitti", "nuscenes", "kitti360"], default="kitti",
                    help="nuscenes (ADR-0016): --seqs is the split (val / test), scene points (ego roof box excluded)")
    args = ap.parse_args()
    from coder.coder_intra import AnyPcc_CoderIntra   # noqa: E402 (needs src or src_fast on the path)

    if args.dataset == "nuscenes":
        from pcc.data import nuscenes
        sp = args.seqs[0]
        files = nuscenes.split_files(ROOT / ("data/nuscenes_test" if sp == "test" else "data/nuscenes"), sp, True,
                                     args.stride)
    elif args.dataset == "kitti360":           # 2026-12-16: KITTI-360 in the KITTI layout (final confirmation, ADR-0018)
        files = lidar.semantickitti_files(ROOT / "data" / "kitti360_seq", list(args.seqs), args.stride)
    else:
        seqs = resolve_seqs(args.seqs[0]) if len(args.seqs) == 1 else resolve_seqs(args.seqs)
        files = lidar.semantickitti_files(ROOT / "data" / "semantickitti", seqs, args.stride)
    if args.frames:
        files = files[: args.frames]
    out_dir = ROOT / "outputs" / "runs" / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    coder = AnyPcc_CoderIntra(model_path=str(CKPT / args.ckpt), device="cuda:0", channels=64, kernel_size=5,
                              posQ=1, preprocess_scale=1.0, preprocess_shift=0.0, is_data_pre_quantized=True)
    print(f"{len(files)} frames, posQ {args.posq}, checkpoint {args.ckpt}", flush=True)
    rows = []
    t_all = time.time()
    for q in args.posq:
        for i, f in enumerate(files):
            xyz = lidar.read_points(f).astype(np.float64)      # nuScenes: scene points (ADR-0016)
            vox = np.unique(np.round((xyz * 1000.0 + lidar.SENSOR_OFFSET_MM) / q).astype(np.int64), axis=0)
            vox = vox.astype(np.float32)
            if i < args.check:
                ok, _, _, st = coder.test(vox)
                nbytes, enc_t, dec_t = st["compressed_size_bytes"], st["enc_time"], st["dec_time"]
            else:
                bs, meta = coder.compress(vox, return_metadata=True)
                nbytes, enc_t, dec_t, ok = len(bs), meta["enc_time"], None, None
            rows.append(dict(file=f, posq=q, n_points=len(xyz), n_vox=len(vox), bytes=nbytes,
                             bpp=8.0 * nbytes / len(xyz), lossless=ok, enc_s=enc_t, dec_s=dec_t))
            if (i + 1) % 50 == 0:
                print(f"  posQ {q}: {i + 1} / {len(files)}, bpp so far "
                      f"{np.mean([r['bpp'] for r in rows if r['posq'] == q]):.4f}", flush=True)
                (out_dir / f"{args.tag}.json").write_text(json.dumps(rows, indent=1))
        rr = [r for r in rows if r["posq"] == q]
        chk = [r["lossless"] for r in rr if r["lossless"] is not None]
        print(f"posQ {q}: frames {len(rr)}, bpp {np.mean([r['bpp'] for r in rr]):.4f}, lossless {sum(chk)}/{len(chk)}, "
              f"enc {np.mean([r['enc_s'] for r in rr]):.3f} s/frame, peak GPU "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(rows, indent=1))
    print(f"done in {time.time() - t_all:.0f} s", flush=True)
    run = init_wandb(args.exp_id, job_type="eval", group="eval-rate",
                     config=dict(codec=f"AnyPcc (official, {IMPL})", ckpt=args.ckpt, seqs=args.seqs, stride=args.stride,
                                 n_frames=len(files), posq=args.posq), enabled=True)
    if run is not None:
        for q in args.posq:
            rr = [r for r in rows if r["posq"] == q]
            run.summary[f"bpp_posQ{q}"] = float(np.mean([r["bpp"] for r in rr]))
        run.finish()


if __name__ == "__main__":
    main()
