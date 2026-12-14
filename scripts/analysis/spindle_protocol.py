"""HB-122 (2026-12-11): the lattice coder under Spindle's evaluation condition (arXiv 2611.37689, Sec. 3): every decoded
point within tau = 2 cm of its original (max Euclidean error), no point lost, the order kept; bits per original point.

The lattice coder already codes every return (duplicates included), laser by laser in the file's order, as its voxel at
posQ; the voxel centre is within posQ * sqrt(3) / 2 of the point: 13.9 mm at posQ 16 (trained), 19.9 mm at posQ 23
(the largest posQ within 2 cm; the model was trained at 4 / 8 / 16 / 32 / 64 only - posQ 23 is an interpolation).
Per frame: the model's range + lateral bits (estimate; the real coder was +0.1% on 11 / 000250, posQ 16), the step
classes as the real encoder codes them (C++ coder: LAT3 or LAT2, the cheaper; nuScenes: the return mask), the header,
the measured maximum error, and whether the file order is laser by laser (the decoder's output order).

  python scripts/analysis/spindle_protocol.py --run EXP-0192 --posq 16 23 --stride 50 --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.data.lidar import resolve_seqs  # noqa: E402  (not pcc.engine.train: it needs a GPU at import)
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback  # noqa: E402

ESC = {4: 0.020, 8: 0.015, 16: 0.010, 32: 0.007, 64: 0.004}       # lateral escape excess (real coder, EXP-0167)


def esc_excess(q: float) -> float:
    ks = sorted(ESC)
    x = math.log2(q)
    for a, b in zip(ks, ks[1:]):
        if a <= q <= b:
            t = (x - math.log2(a)) / (math.log2(b) - math.log2(a))
            return ESC[a] + t * (ESC[b] - ESC[a])
    return ESC[ks[0]] if q < ks[0] else ESC[ks[-1]]


def step_bits(b: dict) -> tuple[float, float, str]:
    """(step bits, header bits, kind) of one frame as the real encoder codes them."""
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    counts = [len(ix) for ix in idx]
    u_list = [b["u"].numpy()[ix].astype(np.int64) for ix in idx]
    th0 = np.array([b["th0"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    th0_q = codec.quant_side(th0, th0 * 0, th0 * 0)[0]
    head = 4 + 3 + 2 * K + 6 * K + 24 + 4
    if "unit" in b:
        unit = float(np.float32(b["unit"].numpy()[0]))
        e = codec.Enc()
        codec.code_steps_mask(e, u_list, counts, codec.mask_offsets(th0_q.astype(np.float64) * codec.Q_TH0, unit))
        # the file order (firing-major, ring-minor) needs each laser's absolute first firing: the decoder's estimate
        # (mask_offsets) is off by -2..+3 (ANA-0021), so 4 bits per laser of correction are counted
        return e.bits["steps"], 8.0 * (head + 4) + 4.0 * K, "mask"
    e2, e3 = codec.Enc(), codec.Enc()
    codec.code_steps(e2, u_list, counts)
    codec.code_steps_xl(e3, u_list, counts, codec.start_units(th0_q))
    if e3.bits["steps"] < e2.bits["steps"]:
        return e3.bits["steps"], 8.0 * head, "lat3"
    return e2.bits["steps"], 8.0 * head, "lat2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0192")
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 23.0])
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--dataset", choices=["kitti", "nuscenes"], default="kitti")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--part", default=None, help="k/n: every n-th file from the k-th (parallel processes)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seqs", nargs="+", default=None, help="kitti: these sequences (with --offset) instead of the split")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--tol", type=float, default=None, help="HB-122: the real encoder's tolerance (m), e.g. 0.02")
    ap.add_argument("--ray-tau", type=float, default=None, help="HB-122 ray mode (stream LATR): points on their rays")
    ap.add_argument("--skip-est", action="store_true", help="only the real coder (with --roundtrip)")
    ap.add_argument("--decode-first", type=int, default=None, help="decode only the first N roundtrip frames")
    ap.add_argument("--roundtrip", type=int, default=0,
                    help="also encode and decode the first N frames with the real coder (CPU): the decoded voxels in "
                         "order against the file's points (order, count, maximum error) and the real bits")
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    if a.dataset == "nuscenes":
        from pcc.data import nuscenes
        root = ROOT / ("data/nuscenes_test" if a.split == "test" else "data/nuscenes")
        files = nuscenes.split_files(root, a.split, True, a.stride)
    else:
        files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti",
                                                            a.seqs or resolve_seqs(a.split), a.stride, a.offset)]
    files = files[: a.limit] if a.limit else files
    if a.part:
        k_, n_ = (int(x) for x in a.part.split("/"))
        files = files[k_::n_]
    ds = frames_for(files, kw)
    rows = []
    mcpu, fbc = model, fb                                  # the real coder runs on the CPU
    if a.roundtrip and a.device != "cpu":
        import copy
        mcpu = copy.deepcopy(model).cpu().eval()
        fbc = None if fb is None else (copy.deepcopy(fb[0]).cpu().eval(), fb[1])
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            n = len(b["p"])
            sb, hb, kind = step_bits(b)
            laser = b["laser"].numpy()
            row = dict(file=files[i], n=n, steps_bpp=sb / n, header_bpp=hb / n, steps_kind=kind,
                       file_order_laser_major=bool((np.diff(laser) >= 0).all()))
            bd = {k: v.to(a.device) for k, v in b.items()}
            p = b["p"].numpy() if "p_orig" not in b else b["p_orig"].numpy()
            if i < a.roundtrip:
                for q in a.posq:
                    stream, se = codec.encode(mcpu, kw, b, q, fbc, tol=a.tol, ray_tau=a.ray_tau)
                    p0 = b["p"].numpy()
                    if a.dataset == "nuscenes" and a.ray_tau is None:
                        row["order_bpp"] = 4.0 * (int(b["laser"].max()) + 1) / n
                    if a.decode_first is not None and i >= a.decode_first:
                        row[f"real_q{q:g}"] = dict(bpp=8.0 * se["bytes"] / n, decoded=False, tol=a.tol, ray_tau=a.ray_tau,
                                                   cells=se.get("cells", 0), enc_s=se["enc_s"],
                                                   steps_bpp=se["est_bits"].get("steps", 0.0) / n,
                                                   range_bpp=se["est_bits"].get("range", 0.0) / n,
                                                   cells_bpp=se["est_bits"].get("cells", 0.0) / n,
                                                   lateral_bpp=se["est_bits"].get("lateral", 0.0) / n)
                        print("roundtrip", files[i], q, row[f"real_q{q:g}"], flush=True)
                        continue
                    vox, sd = codec.decode(mcpu, kw, stream, fbc)
                    vin = np.round((p0 * 1000.0 + OFF_MM) / q).astype(np.int64)
                    if a.ray_tau is not None:                       # LATR: decoded positions
                        same = False
                        ref = p0
                        if sd.get("file_order"):                    # nuScenes: the file's scene points, in order
                            from pcc.data import nuscenes as ns_
                            ref = ns_.read_scan(files[i])[0]
                        err = np.linalg.norm(vox - ref, axis=1).max() if vox.shape == ref.shape else float("nan")
                    else:
                        same = vox.shape == vin.shape and bool((vox == vin).all())
                        err = (np.linalg.norm((vox * q - OFF_MM) / 1000.0 - p0, axis=1).max()
                               if vox.shape == p0.shape else float("nan"))
                    if a.dataset == "nuscenes" and a.ray_tau is None:   # + the firing offsets for the file order
                        row["order_bpp"] = 4.0 * (int(b["laser"].max()) + 1) / n    # (LATR carries them itself)
                    row[f"real_q{q:g}"] = dict(bpp=8.0 * se["bytes"] / n, same_order_and_voxels=same, tol=a.tol,
                                               count_ok=vox.shape == p0.shape, changed=se.get("tol_changed", 0),
                                               ray_tau=a.ray_tau, cells=se.get("cells", 0),
                                               cells_bpp=se["est_bits"].get("cells", 0.0) / n,
                                               mode_bpp=se["est_bits"].get("mode", 0.0) / n,
                                               max_err_mm=float(err * 1000.0), enc_s=se["enc_s"], dec_s=sd["dec_s"],
                                               steps_bpp=se["est_bits"].get("steps", 0.0) / n,
                                               range_bpp=se["est_bits"].get("range", 0.0) / n,
                                               lateral_bpp=se["est_bits"].get("lateral", 0.0) / n)
                    print("roundtrip", files[i], q, row[f"real_q{q:g}"], flush=True)
            for q in ([] if a.skip_est else a.posq):
                bits = model(with_feedback(build_context(bd, q, **kw), fb, bd, q, kw)).double()
                rng, lat = (float(x.sum()) for x in model.last_parts)
                vox = np.round((p * 1000.0 + OFF_MM) / q)
                err = np.linalg.norm((vox * q - OFF_MM) / 1000.0 - p, axis=1).max()
                row[f"q{q:g}"] = dict(range_bpp=rng / n, lateral_bpp=lat / n, esc_bpp=esc_excess(q),
                                      total_bpp=(rng + lat) / n + esc_excess(q) + (sb + hb) / n,
                                      max_err_mm=float(err * 1000.0), bound_mm=q * math.sqrt(3) / 2)
            rows.append(row)
            if i % 50 == 0:
                print(i, {k: (round(v["total_bpp"], 4) if isinstance(v, dict) else v) for k, v in row.items()
                          if k.startswith("q")}, flush=True)
    out = {}
    for q in ([] if a.skip_est else a.posq):
        k = f"q{q:g}"
        out[k] = dict(total_bpp=float(np.mean([r[k]["total_bpp"] for r in rows])),
                      range_bpp=float(np.mean([r[k]["range_bpp"] for r in rows])),
                      lateral_bpp=float(np.mean([r[k]["lateral_bpp"] for r in rows])),
                      max_err_mm=float(np.max([r[k]["max_err_mm"] for r in rows])), bound_mm=q * math.sqrt(3) / 2)
    out["steps_bpp"] = float(np.mean([r["steps_bpp"] for r in rows]))
    out["header_bpp"] = float(np.mean([r["header_bpp"] for r in rows]))
    out["frames"] = len(rows)
    out["laser_major_frames"] = int(sum(r["file_order_laser_major"] for r in rows))
    print(json.dumps(out, indent=1))
    if a.out:
        Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(dict(summary=out, rows=rows), indent=1))


if __name__ == "__main__":
    main()
