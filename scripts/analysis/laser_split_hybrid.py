"""HB-199 first pass (2026-12-19): a laser-split hybrid at coarse rates - the top L lasers (far, sparse returns) by the
lattice, the rest (the lower block's near ground, many returns per voxel at posQ 32 / 64) by the octree, the voxel set
the union of both (a voxel hit from both parts is coded twice; the decoder takes the union).

The lattice decodes the lasers top first (raster order) and a laser's context reads only the rows above, so the top L
lasers' bits in the full frame are exactly their bits on their own: per-point bits of the dev model (range + lateral),
the step stream of the first L lasers as the real encoder codes it (min(LAT2, LAT3), firing units with h_off) and the
compact header scaled to L lasers. The octree part: the AnyPcc + cone estimate on the voxels of the points of lasers
>= L (sensor side information as for the whole scan).

  # lattice side (CPU): per laser, bits and steps for each split L
  python scripts/analysis/laser_split_hybrid.py lattice --run EXP-0253 --stride 200 --posq 16 32 64
  # octree side (GPU, short): the lower part for each split L, and the whole scan
  python scripts/analysis/laser_split_hybrid.py octree --weights outputs/runs/EXP-0202/model_final.pt --stride 200
  python scripts/analysis/laser_split_hybrid.py octree --weights outputs/runs/EXP-0202/model_final.pt --stride 200 --restrict-cones
  python scripts/analysis/laser_split_hybrid.py table [--octree EXP-0202r]

The octree weights here were trained on 00-10 (the test protocol: 08 was in their training set) - a first look only;
a decision would need a dev octree (00-07, 09, 10).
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
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
from pcc.data import lidar  # noqa: E402

OUT = ROOT / "outputs/runs/ANA-HB199"
SPLITS = [0, 8, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64]       # L = number of top lasers by the lattice


def files_for(stride: int) -> list[str]:
    return [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], stride)]


def lattice_side(a):
    import train_lattice as tl
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from pcc.lattice.data import collate
    cfg = tl.load_config(str(ROOT / f"configs/lattice/{a.config}"))
    model, ctx_kw = tl.make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / f"outputs/runs/{a.run}/ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()               # the context and the model on the device (as train_lattice.evaluate)
    fb = tl.load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    files = files_for(a.stride)
    ds = tl.frames_for(files, ctx_kw)
    rows = []
    for i, f in enumerate(files):
        b = collate([ds[i]])
        laser = b["laser"].numpy()
        K = int(laser.max()) + 1
        idx = [np.where(laser == k)[0] for k in range(K)]
        counts = [len(ix) for ix in idx]
        u_list = [b["u"].numpy()[ix].astype(np.int64) for ix in idx]
        th0 = np.array([b["th0"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
        th0_q = codec.quant_side(th0, th0 * 0, th0 * 0)[0]
        steps = {}
        for L in SPLITS:
            if L == 0:
                steps[L] = 0.0
                continue
            e2, e3 = codec.Enc(), codec.Enc()
            codec.code_steps(e2, u_list[:L], counts[:L])
            codec.code_steps_xl(e3, u_list[:L], counts[:L], codec.start_units(th0_q[:L]))
            steps[L] = float(min(e2.bits["steps"], e3.bits["steps"]))
        row = dict(file=f, n=int(len(laser)), K=K, counts=counts, steps=steps, per_laser={})
        bd = {k: v.to(a.device) for k, v in b.items()}
        with torch.no_grad():
            for q in a.posq:
                ctx = tl.with_messages(tl.with_feedback(build_context(bd, q, **ctx_kw), fb, bd, q, ctx_kw), model)
                bits = model(ctx).double().cpu().numpy()
                row["per_laser"][f"{q:g}"] = [float(bits[ix].sum()) for ix in idx]
        rows.append(row)
        print(f"  lattice {i + 1} / {len(files)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"lattice_{a.run}_s{a.stride}.json").write_text(json.dumps(rows))


def octree_side(a):
    from finetune import sensor_any, voxels
    from pcc.anypcc.model import UCMCone
    from pcc.lattice.data import read_lattice
    from torchsparse import SparseTensor
    model = UCMCone(64, 5, device="cuda", cone=True, max_node_mm=a.cone_max_mm)
    model.load_state_dict(torch.load(ROOT / a.weights, map_location="cpu"))
    model.eval()
    files = files_for(a.stride)
    rows = []
    with torch.no_grad():
        for i, f in enumerate(files):
            xyz, laser = read_lattice(f)
            sensor = sensor_any(f, 0.0, with_prev=False)
            row = dict(file=f, n=int(len(xyz)), n_file=int(len(lidar.read_points(f))), bits={})
            for q in a.posq:
                r = {}
                for L in SPLITS:
                    sel = laser >= L
                    if sel.sum() == 0:
                        r[L] = 0.0
                        continue
                    C = voxels(xyz[sel].astype(np.float64), q)
                    x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
                    sen = sensor
                    if a.restrict_cones and L > 0:      # the octree part sees only its own lasers' cones
                        sen = dict(sensor, a=np.array(sensor["a"], dtype=np.float64).copy(),
                                   c=np.array(sensor["c"], dtype=np.float64).copy())
                        sen["a"][:L] = np.nan
                        sen["c"][:L] = np.nan
                    r[L] = float(model(x, sensor=sen, posq=q, return_bits=True))
                row["bits"][f"{q:g}"] = r
            rows.append(row)
            print(f"  octree {i + 1} / {len(files)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = Path(a.weights).parent.name + ("r" if a.restrict_cones else "")
    (OUT / f"octree_{tag}_s{a.stride}.json").write_text(json.dumps(rows))


def elic_side(a):
    """The octree part by a dev-protocol ELiC (trained from scratch on 00-07, 09, 10, e.g. EXP-0164 = ELiC + cone):
    a clean check of the split's direction (AnyPcc's weights all saw 08)."""
    import yaml
    from pcc.data.lidar import quantize
    from pcc.lattice.data import read_lattice, sensor_for
    from pcc.models.factory import build_model
    run_dir = ROOT / "outputs/runs" / a.elic_run
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = build_model(cfg["model"])
    model.load_state_dict(torch.load(run_dir / "model_final.pt", map_location="cpu"))
    model = model.cuda().eval()
    use_sensor = bool(cfg.get("data", {}).get("sensor"))
    files = files_for(a.stride)
    rows = []
    with torch.no_grad():
        for i, f in enumerate(files):
            xyz, laser = read_lattice(f)
            kw = dict(sensor=sensor_for(f)) if use_sensor else {}
            row = dict(file=f, n=int(len(xyz)), bits={})
            for q in a.posq:
                r = {}
                for L in SPLITS:
                    sel = laser >= L
                    if sel.sum() == 0:
                        r[L] = 0.0
                        continue
                    qv = quantize(torch.from_numpy(xyz[sel].astype(np.float64)), q)
                    bxyz = torch.cat([torch.zeros_like(qv[:, :1]), qv], 1).cuda()
                    out = model(bxyz, posq=q, return_details=False, **kw)
                    r[L] = float(out["bits"])
                row["bits"][f"{q:g}"] = r
            rows.append(row)
            print(f"  elic {i + 1} / {len(files)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"octree_{a.elic_run}_s{a.stride}.json").write_text(json.dumps(rows))


def table(a):
    for oh in (0.0, 300.0):
        table_one(a, oh)


def table_one(a, oct_framing: float):
    """oct_framing: bytes added to every split with an octree stream (L < 64) - upstream's AnyPcc container outside
    the arithmetic-coded sub-streams (~200-400 bytes; ANA-0024 4.22, 22:47). The per-frame choice written for
    hybrid_codec.py is the one with the framing (what a real encoder would choose)."""
    lat = {r["file"]: r for r in json.loads((OUT / f"lattice_{a.run}_s{a.stride}.json").read_text())}
    octr = {r["file"]: r for r in json.loads((OUT / f"octree_{a.octree}_s{a.stride}.json").read_text())}
    files = [f for f in lat if f in octr]
    hdr = 300 * 8.0       # the sensor side information once for every split (the compact header, HB-194: ~300 bytes;
    #                       the octree needs the same cones and motion), so it shifts all columns alike
    print(f"laser-split hybrid on 08 every {a.stride}th ({len(files)} frames): lattice {a.run} for the top L lasers, "
          f"octree {a.octree} for the rest; bpp over all points; the octree stream's framing {oct_framing:g} bytes")
    best_L = {f: {} for f in files}       # the encoder's choice per frame and rate (hybrid_codec.py --L-from)
    logs = []
    for q in a.posq:
        qs = f"{q:g}"
        tot = {L: [] for L in SPLITS}
        for f in files:
            la, oc = lat[f], octr[f]
            n = la["n"]
            for L in SPLITS:
                lb = sum(la["per_laser"][qs][:L]) + la["steps"][str(L)]
                ob = oc["bits"][qs][str(L)] + (8.0 * oct_framing if L < 64 else 0.0)
                tot[L].append((lb + ob + hdr) / n)
        T = {L: np.array(v) for L, v in tot.items()}
        best_frame = np.min(np.stack([T[L] for L in SPLITS], 1), 1)
        sysmin = np.minimum(T[0], T[64])
        print(f"  posQ {qs:>2}: octree only {T[0].mean():.4f}, lattice only {T[64].mean():.4f}, per-frame min of the "
              f"two {sysmin.mean():.4f}")
        print("          " + "  ".join(f"L={L}: {T[L].mean():.4f}" for L in SPLITS))
        print(f"          best L per frame {best_frame.mean():.4f} ({100 * (best_frame.mean() / sysmin.mean() - 1):+.2f}% "
              f"vs the per-frame min), lower on {(best_frame < sysmin - 1e-9).mean():.0%}")
        stk = np.stack([T[L] for L in SPLITS], 1)
        inner = [i for i, L in enumerate(SPLITS) if 0 < L < 64]
        arg, arg_in = np.argmin(stk, 1), np.argmin(stk[:, inner], 1)
        for f, i, j in zip(files, arg, arg_in):
            best_L[f][qs] = int(SPLITS[i])
            best_L[f][qs + "_interior"] = int(SPLITS[inner[j]])   # the best split with both parts (the real-stream check)
        logs.append(math.log(best_frame.mean() / sysmin.mean()))
    # the pre-registered criterion 1 (ANA-0024 4.22): the geometric mean of the 5 rates' ratios, posQ 4 / 8 counted as 1
    n_rates = 5
    print(f"  5-rate ratio (geometric mean, the rates not measured here counted as 1): "
          f"{100 * (math.exp(sum(logs) / n_rates) - 1):+.2f}%")
    tag = "" if oct_framing > 0 else "_noframing"
    (OUT / f"best_L_{a.run}_s{a.stride}{tag}.json").write_text(json.dumps(best_L, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["lattice", "octree", "elic", "table"])
    ap.add_argument("--run", default="EXP-0253")
    ap.add_argument("--config", default="EXP-0253_lattice_dev_h_off.yaml")
    ap.add_argument("--weights", default="outputs/runs/EXP-0202/model_final.pt")
    ap.add_argument("--octree", default="EXP-0202")
    ap.add_argument("--elic-run", default="EXP-0164", help="elic: a dev-protocol ELiC run (octree part)")
    ap.add_argument("--cone-max-mm", type=float, default=512.0)
    ap.add_argument("--restrict-cones", action="store_true", help="the octree part gets only the cones of lasers >= L")
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--device", default="cpu", help="lattice: the context and the model (cuda as the trainer's evaluation)")
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 32.0, 64.0])
    a = ap.parse_args()
    {"lattice": lattice_side, "octree": octree_side, "elic": elic_side, "table": table}[a.what](a)


if __name__ == "__main__":
    main()
