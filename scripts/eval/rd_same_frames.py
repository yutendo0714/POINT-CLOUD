"""Score several codecs on the *same frames with the same metric* and compute BD-rates between them.

All D1/D2 values are recomputed here from the decoded files with one pc_error_d call per (codec, rate, frame):
  pc_error_d -a <ref> -b <decoded> --hausdorff=1 --resolution=<peak> -n <ref>
so no codec's own metric code is trusted. References (--ref):
  spcgc  the input in 1 mm units with Open3D normals (kNN=16) as written by SparsePCGC's test script
         (<codec dir>/<frame>_R0_ref.ply); the only option for KITTI, which has no normals
  input  the input file itself, with the normals it carries (MPEG Ford frames)
bpp = bitstream bits / number of input points (the denominator both upstream test scripts use).

Codecs (NAME=PATH, any number):
  --sparsepcgc NAME=<results CSV of test_ours_sparse.py, lossy_gpcc>   decoded: codec/<prefix>/<frame>_R<i>.ply
  --elic NAME=<run folder of scripts/eval/elic_upstream_rd.py>          decoded: posQ<q>/codec/<frame>.ply
  --sparsepcgc-nooffset NAME=<results CSV of a run *with* --offset>
        SparsePCGC without the offset model, without re-running it: the offset model only acts after decoding,
        so the bitstream (bits) is the same, and the decoded cloud is upstream's quantise -> dequantise, rebuilt
        here with upstream's own functions (data_utils.quantize / inout, imported from outputs/work/SparsePCGC).
        Checked against an unmodified no-offset run (see EXP-0054). Needs the .venv-me environment (open3d, ME).

  python scripts/eval/rd_same_frames.py --exp-id EXP-0054 --tag KITTI --ref spcgc \
      --sparsepcgc SparsePCGC+offset=outputs/runs/EXP-0054/spcgc_kitti_offset_data110.csv \
      --elic ELiC=outputs/runs/EXP-0054/KITTI_q1mm --anchor ELiC
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.analysis.bdrate import bd_rate  # noqa: E402

PC_ERROR = ROOT / "outputs" / "tools" / "pc_error_d"
KEYS = {"d1": "mseF,PSNR (p2point)", "d2": "mseF,PSNR (p2plane)",
        "d1_mse": "mseF      (p2point)", "d2_mse": "mseF      (p2plane)"}
SPCGC_POSQ = [4, 8, 16, 32, 64, 128, 256, 512]   # posQuantscale_list of test_ours_sparse.py (R0..R7)


def stem_of(path) -> str:
    return Path(str(path)).name.split(".")[0]


CACHE = ROOT / "outputs" / "cache" / "pc_error"   # results keyed by (files, mtimes, peak): re-scoring is cheap


def pc_error(job: dict) -> dict:
    import hashlib
    import json
    ref, dec = Path(job["ref"]).resolve(), Path(job["dec"]).resolve()
    key = f"{ref}|{ref.stat().st_mtime_ns}|{dec}|{dec.stat().st_mtime_ns}|{job['peak']}"
    cache = CACHE / (hashlib.sha1(key.encode()).hexdigest() + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    cmd = [str(PC_ERROR), "-a", str(ref), "-b", str(dec), "--hausdorff=1",
           f"--resolution={job['peak']}", "-n", str(ref)]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    vals = {}
    for k, name in KEYS.items():
        m = re.search(re.escape(name) + r"\s*:\s*([-+0-9.eE]+|inf)", out)
        vals[k] = float(m.group(1)) if m else float("nan")
    if not any(np.isnan(v) for v in vals.values()):
        CACHE.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(vals))
    return vals


def sparsepcgc_rows(csv: Path) -> list[dict]:
    """bits from the results CSV; decoded files next to it in codec/<prefix>/."""
    prefix = re.sub(r"_data\d+$", "", csv.stem)
    codec_dir = csv.parent / "codec" / prefix
    df = pd.read_csv(csv)
    rows = []
    for _, r in df.iterrows():
        frame = stem_of(r["filedir"])
        for i, q in enumerate(SPCGC_POSQ):
            if f"R{i}_file_size" not in df.columns:
                continue
            rows.append(dict(frame=frame, posQ=q, input=r["filedir"], n_points=int(r["num_points_raw"]),
                             bits=float(r[f"R{i}_file_size"]), dec=str(codec_dir / f"{frame}_R{i}.ply"),
                             spcgc_ref=str(codec_dir / f"{frame}_R0_ref.ply")))
    return rows


def spcgc_nooffset_decode(job: tuple) -> None:
    """Exactly LossyCoderSparse.test(quant_mode='precision', quant_factor=1) with model_offset=None."""
    src, posq, dst = job
    if Path(dst).exists():
        return
    sys.path.insert(0, str(ROOT / "outputs" / "work" / "SparsePCGC"))
    from data_utils.inout import read_coords, write_ply_o3d
    from data_utils.quantize import quantize_precision
    pts = read_coords(src)
    q = np.unique(quantize_precision(pts, precision=1, return_offset=False), axis=0).astype("int32")   # prequantize
    ref = q.min(axis=0) if q.min() < 0 else None
    if ref is not None:
        q = q - ref
    down = np.unique(quantize_precision(q, precision=1 / (1 / posq), quant_mode="round"), axis=0)   # downscale
    up = np.unique(quantize_precision(down, precision=1 / posq, quant_mode="round"), axis=0)        # upscale
    if ref is not None:
        up = up + ref
    write_ply_o3d(dst, up * 1, dtype="float32")   # postquantize (precision 1), written as upstream does


def sparsepcgc_nooffset_rows(csv: Path, workers: int) -> list[dict]:
    rows = sparsepcgc_rows(csv)
    out_dir = csv.parent / "codec" / (re.sub(r"_data\d+$", "", csv.stem) + "_nooffset-rebuilt")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for r in rows:
        r["dec"] = str(out_dir / Path(r["dec"]).name)
        jobs.append((r["input"], r["posQ"], r["dec"]))
    with Pool(workers) as pool:
        pool.map(spcgc_nooffset_decode, jobs, chunksize=4)
    return rows


def elic_rows(run_dir: Path) -> list[dict]:
    rows = []
    for csv in sorted(run_dir.glob("posQ*/*_K*_posQ*.csv")):
        q = int(re.search(r"posQ(\d+)", csv.parent.name).group(1))
        for _, r in pd.read_csv(csv).iterrows():
            rows.append(dict(frame=stem_of(r["in_file"]), posQ=q, input=r["in_file"], bpp=float(r["bpp"]),
                             dec=str(Path(r["out_file"]).with_suffix(".ply"))))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--tag", required=True, help="name for the outputs, e.g. KITTI / Ford")
    ap.add_argument("--ref", choices=["spcgc", "input"], default="spcgc")
    ap.add_argument("--ref-dir", type=Path, default=None,
                    help="references <dir>/<frame>.ply (e.g. written by sparsepcgc_codec.py); overrides --ref spcgc")
    ap.add_argument("--sparsepcgc", nargs="*", default=[])
    ap.add_argument("--elic", nargs="*", default=[])
    ap.add_argument("--sparsepcgc-nooffset", nargs="*", default=[])
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--frames", default=None, help="regex on frame names to keep, e.g. '^Ford_0[23]'")
    ap.add_argument("--peak", type=float, default=30000.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rebuild-only", action="store_true",
                    help="only write the rebuilt no-offset clouds (run in .venv-me), then exit")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    rows = []
    for spec in args.sparsepcgc:
        name, path = spec.split("=", 1)
        rows += [dict(r, codec=name) for r in sparsepcgc_rows(Path(path))]
    for spec in args.sparsepcgc_nooffset:
        name, path = spec.split("=", 1)
        rows += [dict(r, codec=name) for r in sparsepcgc_nooffset_rows(Path(path), args.workers)]
    if args.rebuild_only:
        print(f"[rebuild] no-offset clouds written for {', '.join(args.sparsepcgc_nooffset)}")
        return 0
    spcgc_refs = {r["frame"]: r["spcgc_ref"] for r in rows if "spcgc_ref" in r}
    npts = {r["frame"]: r["n_points"] for r in rows if "n_points" in r}
    for spec in args.elic:
        name, path = spec.split("=", 1)
        rows += [dict(r, codec=name) for r in elic_rows(Path(path))]
    df = pd.DataFrame(rows)
    if args.frames:
        df = df[df["frame"].str.contains(args.frames, regex=True)]
    common = set.intersection(*(set(g["frame"]) for _, g in df.groupby("codec")))   # same frames for all
    df = df[df["frame"].isin(common)].reset_index(drop=True)
    if "bits" in df:   # SparsePCGC rows: full-precision bpp (its CSV rounds bpp to 3 decimals)
        has_bits = df["bits"].notna()
        df.loc[has_bits, "bpp"] = df.loc[has_bits, "bits"] / df.loc[has_bits, "n_points"]
    if args.ref_dir is not None and args.ref == "spcgc":
        refs = {f: str(args.ref_dir / f"{f}.ply") for f in common}
        missing = [f for f, r in refs.items() if not Path(r).exists()]
        if missing:
            raise SystemExit(f"--ref-dir lacks references, e.g. {missing[:3]}")
        df["ref"] = df["frame"].map(refs)
    elif args.ref == "spcgc":
        missing = sorted(common - set(spcgc_refs))
        if missing:
            raise SystemExit(f"--ref spcgc needs a SparsePCGC run for every frame; missing e.g. {missing[:3]}")
        df["ref"] = df["frame"].map(spcgc_refs)
    else:
        df["ref"] = df["input"]
    for p in df["dec"]:
        if not Path(p).exists():
            raise SystemExit(f"missing decoded file {p}")

    jobs = [dict(ref=r, dec=d, peak=args.peak) for r, d in zip(df["ref"], df["dec"])]
    with Pool(args.workers) as pool:
        res = pool.map(pc_error, jobs, chunksize=4)
    df = pd.concat([df, pd.DataFrame(res)], axis=1)
    bad = df[df[["d1", "d2"]].isna().any(axis=1)]
    if len(bad):
        print(f"[warn] {len(bad)} pc_error outputs without D1/D2, e.g. {bad.iloc[0]['dec']}")

    out = ROOT / "outputs" / "runs" / args.exp_id
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.tag}_ref-{args.ref}"
    df.drop(columns=["spcgc_ref"], errors="ignore").to_csv(out / f"rd_same_frames_{tag}_per_frame.csv", index=False)
    curve = df.groupby(["codec", "posQ"]).agg(n_frames=("frame", "size"), bpp=("bpp", "mean"),
                                              d1=("d1", "mean"), d2=("d2", "mean")).reset_index()
    curve.to_csv(out / f"rd_same_frames_{tag}_curves.csv", index=False)
    print(f"[{tag}] {len(common)} frames, peak {args.peak}")
    print(curve.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    anchor = curve[curve["codec"] == args.anchor].sort_values("posQ")
    lines = []
    for name, c in curve.groupby("codec"):
        if name == args.anchor:
            continue
        c = c.sort_values("posQ")
        row = dict(codec=name, anchor=args.anchor)
        for key in ("d1", "d2"):
            try:
                row[f"bd_rate_{key}_%"] = bd_rate(anchor["bpp"], anchor[key], c["bpp"], c[key])
            except ValueError:
                row[f"bd_rate_{key}_%"] = np.nan
        m = anchor.merge(c, on="posQ", suffixes=("_a", "_t"))
        for _, r in m.iterrows():   # same quantisation step: bpp change (meaningful for the lossless-at-posQ part)
            row[f"bpp_change_q{int(r['posQ'])}_%"] = (r["bpp_t"] / r["bpp_a"] - 1) * 100
        lines.append(row)
    summary = pd.DataFrame(lines)
    summary.to_csv(out / f"rd_same_frames_{tag}_bdrate.csv", index=False)
    print(summary.T.to_string(header=False, float_format=lambda v: f"{v:+.2f}"))
    if not args.no_wandb:
        import wandb
        from pcc.utils.tracking import init_wandb
        run = init_wandb(f"{args.exp_id}-{tag}", job_type="eval", group=args.exp_id, tags=["same-frames", args.tag],
                         config=dict(tag=args.tag, ref=args.ref, peak=args.peak, anchor=args.anchor,
                                     n_frames=len(common), codecs=sorted(curve["codec"].unique())))
        if run is not None:
            run.log({"rd_curves": wandb.Table(dataframe=curve), "bd_rates": wandb.Table(dataframe=summary)})
            for _, r in summary.iterrows():
                for k, v in r.items():
                    if k not in ("codec", "anchor"):
                        run.summary[f"{r['codec']}/{k}"] = v
            run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
