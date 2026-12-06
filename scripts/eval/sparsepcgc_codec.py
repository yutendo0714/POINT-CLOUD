"""SparsePCGC as a codec with its official checkpoints and upstream coder classes, scored afterwards.

Replicates test/coder.py LossyCoderSparse.test (quant_mode='precision', quant_factor=1; the lossy_gpcc mode of
test_ours_sparse.py, posQ 4..512) step by step with upstream's own objects - prequantize, downscale,
BasicCoder2.encode, pack_bitstream, unpack_bitstream, decode, upscale, postquantize - with two differences:
  * no metric inside the coding loop: upstream runs pc_error (D1 + D2) and Open3D normals there, about half of
    the time on this machine; every decoded cloud is instead scored once afterwards on the CPU by
    scripts/eval/rd_same_frames.py (same pc_error, same reference), without holding a GPU slot.
  * one decode, two reconstructions: the offset model acts only after decoding, so the decoded tensor is
    upscaled twice - plain grid (no offset) and offset-refined - exactly as the two upstream modes would.
The decoded point set is checked against the encoded one (lossless at posQ; upstream's assert is commented out).

  .venv-me/bin/python scripts/eval/sparsepcgc_codec.py --inputs 'outputs/runs/EXP-0054/inputs/KITTI_q1mm/*.ply' \
      --out outputs/runs/EXP-0054/spcgc/KITTI_q1mm
Output: <out>/{nooffset,offset}/posQ<q>/SPCGC_K5_posQ<q>.csv (in_file, out_file, bpp, ...; decoded .ply next to
out_file, the layout scripts/eval/rd_same_frames.py --elic reads) and <out>/ref/<frame>.ply (1 mm input with
Open3D kNN=16 normals, as upstream writes its reference). Uses outputs/work/SparsePCGC (sparsepcgc_upstream.sh).
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "outputs" / "work" / "SparsePCGC"
CK = Path("/dpl/sparsepcgc/ckpts")
POSQ = [4, 8, 16, 32, 64, 128, 256, 512]   # test_ours_sparse.py, lossy_gpcc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, help="glob of 1 mm .ply frames (unique names)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--posq", type=int, nargs="+", default=POSQ)
    args = ap.parse_args()
    sys.path.insert(0, str(WORK / "test"))
    sys.path.insert(0, str(WORK))
    import MinkowskiEngine as ME
    from coder import BasicCoder2, LossyCoderSparse
    from data_utils.inout import read_coords, write_ply_o3d
    from data_utils.sparse_tensor import sort_sparse_tensor
    from models.model import PCCModel
    from models.model_offset import OffsetModel

    device = torch.device("cuda")
    # exactly as test_ours_sparse.py: test_sparse_lossy()
    model_low = PCCModel(stage=8, kernel_size=5, enc_type="pooling").to(device)
    model_low.load_state_dict(torch.load(CK / "sparse_low" / "epoch_last.pth")["model"])
    model_high = PCCModel(stage=8, kernel_size=5, enc_type="pooling").to(device)
    model_high.load_state_dict(torch.load(CK / "sparse_high" / "epoch_last.pth")["model"])
    basic_coder = BasicCoder2(model_low, model_high, device=device)
    model_offset = OffsetModel(kernel_size=5).to(device)
    model_offset.load_state_dict(torch.load(CK / "sparse_offset" / "epoch_last.pth")["model"])
    coder = LossyCoderSparse(basic_coder, model_offset=None, device=device)   # its upscale() = no offset

    files = sorted(glob.glob(args.inputs if Path(args.inputs).is_absolute() else str(ROOT / args.inputs)))
    rows = {v: {q: [] for q in args.posq} for v in ("nooffset", "offset")}
    for fi, filedir in enumerate(files):
        frame = Path(filedir).name.split(".")[0]
        points_raw = read_coords(filedir)
        num_points_raw = points_raw.shape[0]
        ref = args.out / "ref" / f"{frame}.ply"
        if not ref.exists():
            ref.parent.mkdir(parents=True, exist_ok=True)
            write_ply_o3d(str(ref), points_raw, normal=True, knn=16)   # as upstream's <dec>_ref.ply
        points_q, meta_info = coder.prequantize(points_raw, quant_mode="precision", quant_factor=1)
        coords = torch.tensor(points_q).int()
        feats = torch.ones((len(points_q), 1)).float()
        coords, feats = ME.utils.sparse_collate([coords], [feats])
        x = ME.SparseTensor(features=feats, coordinates=coords, tensor_stride=1, device=device)
        for posq in args.posq:
            bin_dir = args.out / "bin" / f"posQ{posq}" / f"{frame}.bin"
            bin_dir.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            x_down = coder.downscale(x, posq)
            bitstream_list = basic_coder.encode(x_down)
            torch.cuda.synchronize()
            enc_time = time.time() - t0
            bits = basic_coder.pack_bitstream(bitstream_list, str(bin_dir))
            bitstream_list_dec = basic_coder.unpack_bitstream(str(bin_dir))
            t0 = time.time()
            x_dec = basic_coder.decode(bitstream_list_dec)
            torch.cuda.synchronize()
            dec_time = time.time() - t0
            a, b = sort_sparse_tensor(x_down).C, sort_sparse_tensor(x_dec).C
            lossless = bool(a.shape == b.shape and (a == b).all())
            for variant in ("nooffset", "offset"):
                t0 = time.time()
                if variant == "nooffset":
                    coords_dec = coder.upscale(x_dec, posq)
                else:
                    coords_dec = model_offset.upscale(x_dec, posQuantscale=posq)   # LossyCoderSparse.upscale
                points_dec = coder.postquantize(coords_dec, meta_info, quant_mode="precision", quant_factor=1)
                up_time = time.time() - t0
                dec = args.out / variant / f"posQ{posq}" / "codec" / f"{frame}.ply"
                dec.parent.mkdir(parents=True, exist_ok=True)
                write_ply_o3d(str(dec), points_dec, dtype="float32")
                rows[variant][posq].append(dict(
                    in_file=filedir, out_file=str(dec.with_suffix(".bin")), bits=bits, n_points=num_points_raw,
                    bpp=bits / num_points_raw, num_points_dec=int(points_dec.shape[0]), enc_time=enc_time,
                    dec_time=dec_time + up_time, lossless_ok=lossless))
            torch.cuda.empty_cache()   # keep the reserved memory near what is used (shares the GPU); no effect on values
        print(f"[spcgc] {fi + 1}/{len(files)} {frame}: N={num_points_raw} "
              f"bpp(posQ{args.posq[0]})={rows['offset'][args.posq[0]][-1]['bpp']:.3f} "
              f"enc {rows['offset'][args.posq[0]][-1]['enc_time']:.1f}s "
              f"max GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        for variant, by_q in rows.items():   # keep the CSVs current (resumable reading, partial results)
            for posq, r in by_q.items():
                d = args.out / variant / f"posQ{posq}"
                pd.DataFrame(r).to_csv(d / f"SPCGC_K5_posQ{posq}.csv", index=False)
    summary = []
    for variant, by_q in rows.items():
        for posq, r in by_q.items():
            df = pd.DataFrame(r)
            summary.append(dict(variant=variant, posQ=posq, n=len(df), bpp=df["bpp"].mean(),
                                enc_time=df["enc_time"].mean(), dec_time=df["dec_time"].mean(),
                                lossless_ok=bool(df["lossless_ok"].all())))
    out = pd.DataFrame(summary)
    out.to_csv(args.out / "summary.csv", index=False)
    print(out.to_string(index=False))
    return 0 if out["lossless_ok"].all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
