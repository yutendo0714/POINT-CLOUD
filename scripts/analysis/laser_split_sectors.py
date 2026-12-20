"""HB-199b (2026-12-19): the laser split chosen per azimuth sector - an estimate.

HB-199 chooses one split L per frame (the top L lasers by the lattice, the rest by the octree; the decoder takes the
union of the voxels). Which coder is cheaper for a laser's returns depends on what the laser sees (near objects or far
ground), and that differs by azimuth within a frame. Here L is chosen per sector of azimuth:
  * lattice: the model's bits per return from the whole frame's context (as laser_split_hybrid.py), summed per
    (laser, azimuth bin); the steps of the top-L lasers (the real step coder) spread over the bins by returns.
  * octree: AnyPcc + cone (0202) on the returns of lasers >= L, the bits of every node summed per azimuth bin of the
    node's centre (UCMCone._collect).
  * per frame and n sectors (unions of NB bins), L_s = argmin over SPLITS of lattice(s, L) + octree(s, L); the choice
    costs n * 4 bits; the header (300 bytes) once, as in laser_split_hybrid.py.
The decomposition ignores the context across the sectors' borders (the lattice's row windows and its history, the
octree's convolutions); `exact` recomputes the chosen configurations on the actual subsets (the lattice model on the
lattice part's own context, the real step coder on its returns, the octree on the rest).

  python scripts/analysis/laser_split_sectors.py lattice --run EXP-0253 --config EXP-0253_lattice_dev_h_off.yaml
  python scripts/analysis/laser_split_sectors.py octree
  python scripts/analysis/laser_split_sectors.py table --run EXP-0253
  python scripts/analysis/laser_split_sectors.py exact --run EXP-0253 --config EXP-0253_lattice_dev_h_off.yaml --n-sec 8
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
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
from pcc.data import lidar  # noqa: E402

OUT = ROOT / "outputs/runs/ANA-HB199"
SPLITS = [0, 8, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64]
NB = 32                     # azimuth bins; a sector is a run of NB / n bins
OFF = 131072.0
HDR = 300 * 8.0


def files_for(stride: int, dataset: str = "dev") -> list[str]:
    """dev: 08 every stride-th scan; test / kitti360: the final tables' frames (final_tables.py: 11-21 every 10th
    scan kept where the scan number is a multiple of 50 - 413 frames; KITTI-360 drives every 10th - 828 frames)."""
    if dataset == "dev":
        return [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], stride)]
    if dataset == "test":
        fs = lidar.semantickitti_files(ROOT / "data/semantickitti", lidar.KITTI_TEST, 10)
        return [str(f) for f in fs if int(Path(f).stem) % 50 == 0]
    assert dataset == "kitti360", dataset
    return [str(f) for f in lidar.semantickitti_files(ROOT / "data/kitti360_seq", lidar.KITTI360_DRIVES, 10)]


def out_tag(a) -> str:
    return f"s{a.stride}" if a.dataset == "dev" else a.dataset


def az_bin(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.clip(((np.arctan2(y, x) + math.pi) / (2 * math.pi) * NB).astype(np.int64), 0, NB - 1)


def load_lattice(a):
    import train_lattice as tl
    cfg = tl.load_config(str(ROOT / f"configs/lattice/{a.config}"))
    model, ctx_kw = tl.make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / f"outputs/runs/{a.run}/ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()               # the context and the model on the device (as train_lattice.evaluate)
    fb = tl.load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    return tl, model, ctx_kw, fb


def steps_bits(codec, b: dict, keep: np.ndarray | None = None) -> float:
    """The real step coder's bits (the shorter of LAT2 / LAT3) on the returns kept (all lasers' rows, gaps included)."""
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    sel = np.ones(len(laser), bool) if keep is None else keep
    idx = [np.where((laser == k) & sel)[0] for k in range(K)]
    counts = [len(ix) for ix in idx]
    u_list = [b["u"].numpy()[ix].astype(np.int64) for ix in idx]
    th0 = np.array([b["th0"].numpy()[np.where(laser == k)[0][0]] for k in range(K)])
    th0_q = codec.quant_side(th0, th0 * 0, th0 * 0)[0]
    e2, e3 = codec.Enc(), codec.Enc()
    codec.code_steps(e2, u_list, counts)
    codec.code_steps_xl(e3, u_list, counts, codec.start_units(th0_q))
    return float(min(e2.bits["steps"], e3.bits["steps"]))


def lattice_side(a):
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from pcc.lattice.data import collate
    tl, model, ctx_kw, fb = load_lattice(a)
    files = files_for(a.stride, a.dataset)
    ds = tl.frames_for(files, ctx_kw)
    reuse = {}
    if a.steps_from:                        # the steps depend on the data and h_off only: reuse another run's counts
        reuse = {r["file"]: r["steps"] for r in json.loads((OUT / a.steps_from).read_text())}
    rows = []
    for i, f in enumerate(files):
        b = collate([ds[i]])
        laser = b["laser"].numpy()
        K = int(laser.max()) + 1
        p = b["p"].numpy()
        bins = az_bin(p[:, 0], p[:, 1])
        cnt = np.zeros((K, NB))
        np.add.at(cnt, (laser, bins), 1.0)
        steps = {}
        for L in SPLITS:
            if f in reuse and str(L) in reuse[f]:
                steps[L] = float(reuse[f][str(L)])
            else:
                steps[L] = 0.0 if L == 0 else steps_bits(codec, b, laser < L)
        row = dict(file=f, n=int(len(laser)), K=K, cnt=cnt.tolist(), steps=steps, bits={})
        bd = {k: v.to(a.device) for k, v in b.items()}
        with torch.no_grad():
            for q in a.posq:
                ctx = tl.with_messages(tl.with_feedback(build_context(bd, q, **ctx_kw), fb, bd, q, ctx_kw), model)
                bits = model(ctx).double().cpu().numpy()
                lb = np.zeros((K, NB))
                np.add.at(lb, (laser, bins), bits)
                row["bits"][f"{q:g}"] = lb.tolist()
        rows.append(row)
        print(f"  lattice {i + 1} / {len(files)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"sec_lattice_{a.run}_{out_tag(a)}.json").write_text(json.dumps(rows))


def octree_model(a):
    from pcc.anypcc.model import UCMCone
    model = UCMCone(64, 5, device="cuda", cone=True, max_node_mm=a.cone_max_mm, prev=a.prev)
    model.load_state_dict(torch.load(ROOT / a.weights, map_location="cpu"))
    return model.eval()


def octree_bits(model, xyz: np.ndarray, sensor: dict, q: float, per_bin: bool):
    from finetune import voxels
    from torchsparse import SparseTensor
    C = voxels(xyz.astype(np.float64), q)
    x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
    model._collect = [] if per_bin else None
    tot = float(model(x, sensor=sensor, posq=q, return_bits=True))
    if not per_bin:
        return tot
    cen = torch.cat([c for c, _ in model._collect]).double().cpu().numpy()
    nb = torch.cat([v for _, v in model._collect]).double().cpu().numpy()
    model._collect = None
    xy = cen[:, :2] * q - OFF
    pb = np.zeros(NB)
    np.add.at(pb, az_bin(xy[:, 0], xy[:, 1]), nb)
    assert abs(pb.sum() - tot) <= 1e-3 * max(tot, 1.0), (pb.sum(), tot)
    return tot, pb


def octree_side(a):
    from finetune import sensor_any
    from pcc.lattice.data import read_lattice
    model = octree_model(a)
    files = files_for(a.stride, a.dataset)
    rows = []
    with torch.no_grad():
        for i, f in enumerate(files):
            xyz, laser = read_lattice(f)
            sensor = sensor_any(f, 0.0, with_prev=bool(a.prev))
            row = dict(file=f, n=int(len(xyz)), bits={}, total={})
            for q in a.posq:
                r, t = {}, {}
                for L in SPLITS:
                    sel = laser >= L
                    if sel.sum() == 0:
                        r[L], t[L] = [0.0] * NB, 0.0
                        continue
                    t[L], pb = octree_bits(model, xyz[sel], sensor, q, True)
                    r[L] = pb.tolist()
                row["bits"][f"{q:g}"] = r
                row["total"][f"{q:g}"] = t
            rows.append(row)
            print(f"  octree {i + 1} / {len(files)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = Path(a.weights).parent.name
    (OUT / f"sec_octree_{tag}_{out_tag(a)}.json").write_text(json.dumps(rows))


OCT_FRAMING = [0.0]          # bytes of the octree stream's container (ANA-0024 4.22: 300 for the decision); --oct-framing


def framing_bits(Ls) -> float:
    return 8.0 * OCT_FRAMING[0] if any(L < 64 for L in Ls) else 0.0


def rows64(x) -> np.ndarray:
    """(K, NB) -> (64, NB). A frame whose lowest lasers have no returns has K < 64 (3 of the 413 test frames:
    K = 60, 60, 63; the final round's hybrid job stopped on it, 2026-12-20 13:23): the missing rows hold no returns
    and no bits, so a split L >= K keeps every laser on the lattice."""
    x = np.asarray(x, dtype=np.float64)
    K = max(SPLITS)
    return np.concatenate([x, np.zeros((K - len(x), x.shape[1]))]) if len(x) < K else x


def choose_dp(la: dict, oc: dict, qs: str, n_sec: int, lam: float):
    """The per-sector split with a cost of lam bits per laser whose coder changes at a sector border (the row is
    interrupted: the lattice's context across the gap, the steps): min over {L_s} of sum_s c(s, L_s) +
    lam * sum_s |L_s - L_{s+1}| (circular), by dynamic programming over the sectors for each choice of L_0.
    -> (total bits, [L per sector])."""
    lb = rows64(la["bits"][qs])
    cnt = rows64(la["cnt"])
    cum = np.concatenate([np.zeros((1, NB)), np.cumsum(lb, 0)])
    ccum = np.concatenate([np.zeros((1, NB)), np.cumsum(cnt, 0)])
    w = NB // n_sec
    C = np.zeros((n_sec, len(SPLITS)))
    for s in range(n_sec):
        sl = slice(s * w, (s + 1) * w)
        for j, L in enumerate(SPLITS):
            st = 0.0
            if L > 0 and ccum[L].sum() > 0:
                st = la["steps"][str(L)] * ccum[L][sl].sum() / ccum[L].sum()
            C[s, j] = cum[L][sl].sum() + st + float(np.sum(oc["bits"][qs][str(L)][sl]))
    Lv = np.array(SPLITS, dtype=np.float64)
    T = lam * np.abs(Lv[:, None] - Lv[None, :])           # transition cost between neighbouring sectors
    best = None
    for j0 in range(len(SPLITS)):                          # fix the first sector's split (the ring closes on it)
        D = np.full(len(SPLITS), np.inf)
        D[j0] = C[0, j0]
        back = []
        for s in range(1, n_sec):
            M = D[:, None] + T
            arg = np.argmin(M, 0)
            back.append(arg)
            D = M[arg, np.arange(len(SPLITS))] + C[s]
        D = D + T[:, j0]
        jl = int(np.argmin(D))
        if best is None or D[jl] < best[0]:
            path = [jl]
            for arg in reversed(back):
                path.append(int(arg[path[-1]]))
            best = (float(D[jl]), [SPLITS[j] for j in reversed(path)])
    side = 0.0 if n_sec == 1 else 4.0 * n_sec
    return best[0] + HDR + side + framing_bits(best[1]), best[1]


def choose(la: dict, oc: dict, qs: str, n_sec: int):
    """-> (total bits, [L per sector]) of the decomposed estimate for one frame."""
    lb = rows64(la["bits"][qs])                     # (64, NB)
    cnt = rows64(la["cnt"])
    cum = np.concatenate([np.zeros((1, NB)), np.cumsum(lb, 0)])           # bits of the top L lasers per bin
    ccum = np.concatenate([np.zeros((1, NB)), np.cumsum(cnt, 0)])
    w = NB // n_sec
    tot, Ls = 0.0, []
    for s in range(n_sec):
        sl = slice(s * w, (s + 1) * w)
        best = None
        for L in SPLITS:
            st = 0.0
            if L > 0 and ccum[L].sum() > 0:
                st = la["steps"][str(L)] * ccum[L][sl].sum() / ccum[L].sum()
            c = cum[L][sl].sum() + st + float(np.sum(oc["bits"][qs][str(L)][sl]))
            if best is None or c < best[0]:
                best = (c, L)
        tot += best[0]
        Ls.append(best[1])
    side = 0.0 if n_sec == 1 else 4.0 * n_sec
    return tot + HDR + side + framing_bits(Ls), Ls


def table(a):
    lat = {r["file"]: r for r in json.loads((OUT / f"sec_lattice_{a.run}_{out_tag(a)}.json").read_text())}
    octr = {r["file"]: r for r in json.loads((OUT / f"sec_octree_{a.octree}_{out_tag(a)}.json").read_text())}
    files = [f for f in lat if f in octr]
    print(f"per-sector laser split on 08 every {a.stride}th ({len(files)} frames), lattice {a.run}, octree {a.octree}: "
          f"bpp over all points (decomposed estimate)")
    choice = {f: {} for f in files}
    for q in a.posq:
        qs = f"{q:g}"
        n = np.array([lat[f]["n"] for f in files], dtype=np.float64)
        L0 = np.array([(np.sum(octr[f]["bits"][qs]["0"]) + HDR + 8.0 * OCT_FRAMING[0]) for f in files]) / n
        L64 = np.array([(np.sum(lat[f]["bits"][qs]) + lat[f]["steps"]["64"] + HDR) for f in files]) / n
        sysmin = np.minimum(L0, L64)
        line = f"  posQ {qs:>2}: octree only {L0.mean():.4f}, lattice only {L64.mean():.4f}, min {sysmin.mean():.4f}"
        res = {}
        for ns in (1, 2, 4, 8, 16, 32):
            t = []
            for f in files:
                if a.lam > 0 and ns > 1:
                    tb, Ls = choose_dp(lat[f], octr[f], qs, ns, a.lam)
                else:
                    tb, Ls = choose(lat[f], octr[f], qs, ns)
                t.append(tb / lat[f]["n"])
                choice[f][f"{qs}_{ns}"] = dict(Ls=Ls, bpp=tb / lat[f]["n"])
            t = np.minimum(np.array(t), sysmin)         # the encoder may still pick one coder for the whole frame
            res[ns] = t
        print(line)
        print("          " + "  ".join(f"{ns} sec: {res[ns].mean():.4f} ({100 * (res[ns].mean() / sysmin.mean() - 1):+.2f}%)"
                                     for ns in res))
    (OUT / f"sec_choice_{a.run}_{out_tag(a)}{a.tag}.json").write_text(json.dumps(choice))


def exact(a):
    """The chosen per-sector configurations recomputed on the actual subsets (borders included)."""
    from finetune import sensor_any
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from pcc.lattice.data import collate
    tl, model, ctx_kw, fb = load_lattice(a)
    om = octree_model(a)
    choice = json.loads((OUT / f"sec_choice_{a.run}_{out_tag(a)}{a.tag}.json").read_text())
    lat = {r["file"]: r for r in json.loads((OUT / f"sec_lattice_{a.run}_{out_tag(a)}.json").read_text())}
    files = [f for f in files_for(a.stride, a.dataset) if f in choice][:: a.every]
    ds = tl.frames_for(files, ctx_kw)
    rows = []
    for i, f in enumerate(files):
        b = collate([ds[i]])
        laser = b["laser"].numpy()
        p = b["p"].numpy()
        bins = az_bin(p[:, 0], p[:, 1])
        sensor = sensor_any(f, 0.0, with_prev=bool(a.prev))
        row = dict(file=f, n=int(len(laser)))
        for q in a.posq:
            qs = f"{q:g}"
            for ns in a.n_sec:
                Ls = choice[f][f"{qs}_{ns}"]["Ls"]
                w = NB // ns
                Lp = np.array(Ls)[bins // w]                     # the split at each return's sector
                keep = laser < Lp
                dec = dict(n_lat=int(keep.sum()))
                with torch.no_grad():
                    if keep.sum() > 0:
                        kt = torch.from_numpy(keep)
                        bt = {k: (v[kt] if k not in ("pp", "fid_pp") and v.shape[:1] == kt.shape else v).to(a.device)
                              if torch.is_tensor(v) else v for k, v in b.items()}     # the previous scan stays whole
                        ctx = tl.with_messages(tl.with_feedback(build_context(bt, q, **ctx_kw), fb, bt, q, ctx_kw), model)
                        dec["lat"] = float(model(ctx).double().sum().cpu())
                        dec["steps"] = steps_bits(codec, b, keep)
                    else:
                        dec["lat"] = dec["steps"] = 0.0
                    dec["oct"] = octree_bits(om, p[~keep], sensor, q, False) if (~keep).sum() > 0 else 0.0
                side = 0.0 if ns == 1 else 4.0 * ns
                dec["bpp"] = (dec["lat"] + dec["steps"] + dec["oct"] + HDR + side + framing_bits(Ls)) / len(laser)
                dec["Ls"] = Ls
                dec["est_bpp"] = choice[f][f"{qs}_{ns}"]["bpp"]          # the decomposed estimate (borders ignored)
                row[f"{qs}_{ns}"] = dec
        rows.append(row)
        print(json.dumps({k: (v if not isinstance(v, dict) else {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                                                   for kk, vv in v.items()}) for k, v in row.items()}),
              flush=True)
    (OUT / f"sec_exact_{a.run}_{out_tag(a)}{a.tag}.json").write_text(json.dumps(rows))


def seg_steps_bits(codec, b: dict, keep: np.ndarray, n_sec: int) -> tuple[float, int]:
    """Segment-aware steps (an estimate of a coder that knows the per-sector splits): each laser's kept returns are
    cut where the row skips returns of other sectors' rule; every segment is coded as its own LAT2 row (its first
    return free), plus per cut the end of the previous segment (a step past the sector's end, 4 bits) and the next
    segment's start from its sector's border (Exp-Golomb of the units, + 2 bits for the side of the border).
    -> (bits, cuts)."""
    from pcc.lattice.context import UNIT
    laser = b["laser"].numpy()
    p = b["p"].numpy()
    az = np.arctan2(p[:, 1], p[:, 0])
    u = b["u"].numpy().astype(np.int64)
    K = int(laser.max()) + 1
    w = 2 * math.pi / n_sec
    u_list, counts, extra, cuts = [], [], 0.0, 0
    for k in range(K):
        ix = np.where(laser == k)[0]
        kk = np.where(keep[ix])[0]
        if len(kk) == 0:
            continue
        brk = np.where(np.diff(kk) > 1)[0]
        starts = np.concatenate([[0], brk + 1])
        ends = np.concatenate([brk + 1, [len(kk)]])
        for j, (a0, a1) in enumerate(zip(starts, ends)):
            seg = ix[kk[a0:a1]]
            u_list.append(u[seg] - u[seg[0]])
            counts.append(len(seg))
            if j > 0:
                cuts += 1
                az0 = az[seg[0]] + math.pi
                off = min(az0 % w, w - az0 % w) / UNIT
                extra += 4.0 + 2.0 + 2 * math.floor(math.log2(off + 1.0)) + 1
    e2 = codec.Enc()
    codec.code_steps(e2, u_list, counts)
    return float(e2.bits["steps"]) + extra, cuts


def segsteps(a):
    """The exact rows of a tag with the steps recounted by seg_steps_bits (the encoder keeps the cheaper count)."""
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    tl, _, ctx_kw, _ = load_lattice(a)
    rows = json.loads((OUT / f"sec_exact_{a.run}_{out_tag(a)}{a.tag}.json").read_text())
    ds = tl.frames_for([r["file"] for r in rows], ctx_kw)
    for i, r in enumerate(rows):
        b = collate([ds[i]])
        laser = b["laser"].numpy()
        pp = b["p"].numpy()
        bins = az_bin(pp[:, 0], pp[:, 1])
        for key in [k for k in r if "_" in k and k[0].isdigit()]:
            ns = int(key.split("_")[1])
            Lp = np.array(r[key]["Ls"])[bins // (NB // ns)]
            keep = laser < Lp
            sb, cuts = seg_steps_bits(codec, b, keep, ns) if keep.sum() else (0.0, 0)
            r[key]["steps_seg"], r[key]["cuts"] = sb, cuts
            r[key]["bpp_seg"] = r[key]["bpp"] + (min(sb, r[key]["steps"]) - r[key]["steps"]) / r["n"]
        print(f"  segsteps {i + 1} / {len(rows)}", flush=True)
    (OUT / f"sec_exact_{a.run}_{out_tag(a)}{a.tag}_seg.json").write_text(json.dumps(rows))
    for q in a.posq:
        qs = f"{q:g}"
        one = np.array([r[f"{qs}_1"]["bpp"] for r in rows])
        for ns in a.n_sec:
            k = f"{qs}_{ns}"
            if k not in rows[0]:
                continue
            ex = np.array([r[k]["bpp"] for r in rows])
            sg = np.array([r[k]["bpp_seg"] for r in rows])
            print(f"  posQ {qs} {ns:2d} sec: exact {ex.mean():.4f} ({100 * (ex.mean() / one.mean() - 1):+.2f}% vs 1 sec), "
                  f"segment-aware steps {sg.mean():.4f} ({100 * (sg.mean() / one.mean() - 1):+.2f}%), cuts "
                  f"{np.mean([r[k]['cuts'] for r in rows]):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["lattice", "octree", "table", "exact", "segsteps"])
    ap.add_argument("--run", default="EXP-0253")
    ap.add_argument("--config", default="EXP-0253_lattice_dev_h_off.yaml")
    ap.add_argument("--weights", default="outputs/runs/EXP-0202/model_final.pt")
    ap.add_argument("--octree", default="EXP-0202")
    ap.add_argument("--cone-max-mm", type=float, default=512.0)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 32.0, 64.0])
    ap.add_argument("--n-sec", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--every", type=int, default=1, help="exact: every n-th frame of the table's")
    ap.add_argument("--lam", type=float, default=0.0, help="table: bits per interrupted row at a sector border (DP)")
    ap.add_argument("--tag", default="", help="suffix of the choice / exact files (e.g. _lam45)")
    ap.add_argument("--dataset", default="dev", choices=["dev", "test", "kitti360"],
                    help="test / kitti360: the final tables' frames (the final confirmation only, ADR-0018)")
    ap.add_argument("--prev", default=None, choices=["raw", "render", "both"],
                    help="the octree with the previous scan (EXP-0203: both); the reference is the whole previous scan")
    ap.add_argument("--splits", type=int, nargs="*", default=None, help="the L values (default SPLITS)")
    ap.add_argument("--steps-from", default=None,
                    help="lattice: a sec_lattice_*.json of the same frames and h_off whose step counts are reused")
    ap.add_argument("--device", default="cpu", help="lattice / exact: the context and the lattice model (cuda: as the "
                                                     "trainer's evaluation)")
    ap.add_argument("--oct-framing", type=float, default=0.0,
                    help="table / exact: bytes added once when any sector has an octree part (300 for the decision)")
    a = ap.parse_args()
    OCT_FRAMING[0] = a.oct_framing
    if a.splits:                            # a smaller set of splits (0 and 64 always: the octree / the lattice alone)
        SPLITS[:] = sorted(set(a.splits) | {0, 64})
    {"lattice": lattice_side, "octree": octree_side, "table": table, "exact": exact, "segsteps": segsteps}[a.what](a)


if __name__ == "__main__":
    main()
