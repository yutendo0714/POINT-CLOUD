"""Train / evaluate the learned range coder on the acquisition graph (pcc.lattice.model, HB-87).

  source env/activate.sh
  scripts/tmux/launch.sh pcc-<name> outputs/logs/exp/<EXP-ID>.log python scripts/lattice/train_lattice.py \
      configs/lattice/<EXP>.yaml
  python scripts/lattice/train_lattice.py configs/lattice/<EXP>.yaml --eval-only   # final checkpoint

Bits are range bits per input point (duplicates included), the mean over frames of the per-frame mean, as all our
bpp. The other parts of a lattice coder (which firings returned, the per-firing step classes, the lateral voxel
corrections, the sensor model) are estimated in ANA-0010 and added there.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context, with_tiling  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate, full_lattice_only  # noqa: E402
from pcc.lattice.model import MSG_G, msg_groups, OFF_MM, LatticeRangeModel  # noqa: E402
from pcc.utils.tracking import init_wandb  # noqa: E402

SEQS = {"dev_train": lidar.KITTI_DEV_TRAIN, "dev_val": lidar.KITTI_DEV_VAL, "train": lidar.KITTI_TRAIN,
        "test": lidar.KITTI_TEST}


def deep_merge(base: dict, child: dict) -> dict:
    out = dict(base)
    for k, v in child.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if "base" in cfg:
        cfg = deep_merge(load_config(str(ROOT / cfg.pop("base"))), cfg)
    return cfg


N_MOTION = 3          # HB-210: log parallax across the ray, the motion along it, log displacement
N_TC = 4              # HB-211: the previous scan's fit at L1 and U (log residual, valid flag each)


def make_model(mcfg: dict) -> tuple[LatticeRangeModel, dict]:
    rows = tuple((int(o), tuple(int(a) for a in offs)) for o, offs in mcfg.get("rows_above", []))
    prev = int(mcfg.get("prev", 4))
    nxt = int(mcfg.get("next", 0))
    temporal = int(mcfg.get("temporal", 0))
    trows = tuple(int(x) for x in mcfg.get("temporal_rows", [0]))          # 2026-12-16: previous-scan lasers
    tboth = int(mcfg.get("temporal_both", 0)) if temporal else 0     # HB-173: rendered previous-scan slots too
    n_slots = prev + nxt + sum(len(offs) for _, offs in rows) + temporal * len(trows) + tboth
    order = str(mcfg.get("order", "raster"))
    planes = bool(mcfg.get("planes", False))
    selfsim = bool(mcfg.get("selfsim", False))
    hyp = bool(mcfg.get("hyp", False))
    n_hyp = 4 if hyp else 0
    n_msg = MSG_G if mcfg.get("messages", False) else 0   # HB-181: the neighbours' messages per slot
    model = LatticeRangeModel(n_slots, width=int(mcfg.get("width", 256)), depth=int(mcfg.get("depth", 3)),
                              K=int(mcfg.get("K", 5)), anchors=bool(mcfg.get("anchors", False)),
                              n_glob=5 + (order != "raster") + 4 * planes + 3 * selfsim + 2 * n_hyp, n_hyp=n_hyp,
                              slot_feats=6 if mcfg.get("fb_base") else 5,
                              lateral=bool(mcfg.get("lateral", False)),
                              anchor_ptr=bool(mcfg.get("anchor_ptr", False)),
                              anchor_free=bool(mcfg.get("anchor_free", False)),
                              anchor_mode=str(mcfg.get("anchor_mode", "")),
                              slot_groups=tuple([prev] + ([nxt] if nxt else []) + [len(offs) for _, offs in rows]
                                                + ([temporal] * len(trows) if temporal else []) + ([tboth] if tboth else [])))
    model.messages = bool(n_msg)
    if n_msg:
        # HB-181: the message features enter the first layer with zero weights, so the model starts exactly as the same
        # configuration without messages (same seed: the same initial values); the RNG state is kept
        assert not mcfg.get("anchor_ptr"), "messages: not with anchor_ptr (its slot features)"
        F0 = 6 if mcfg.get("fb_base") else 5
        lin = model.mlp[0]
        st_ = torch.get_rng_state()
        new = torch.nn.Linear(lin.in_features + n_slots * n_msg, lin.out_features)
        torch.set_rng_state(st_)
        with torch.no_grad():
            new.weight.zero_()
            new.bias.copy_(lin.bias)
            for s_ in range(n_slots):
                new.weight[:, s_ * (F0 + n_msg):s_ * (F0 + n_msg) + F0] = lin.weight[:, s_ * F0:(s_ + 1) * F0]
            new.weight[:, n_slots * (F0 + n_msg):] = lin.weight[:, n_slots * F0:]
        model.mlp[0] = new
    n_extra = (N_MOTION if temporal and mcfg.get("temporal_motion", False) else 0) \
        + (N_TC if temporal and mcfg.get("temporal_consistency", False) else 0)
    if n_extra:
        # HB-210 / HB-211: extra global features (the scans' relative motion; the previous scan's fit at the decoded
        # neighbours) inserted after the other global features with zero weights in the first layer - the model starts
        # exactly as the same configuration without them (same seed: the same initial values; the RNG state is kept)
        lin = model.mlp[0]
        pos = lin.in_features - model.emb.embedding_dim            # the laser embedding's columns come last
        st_ = torch.get_rng_state()
        new = torch.nn.Linear(lin.in_features + n_extra, lin.out_features)
        torch.set_rng_state(st_)
        with torch.no_grad():
            new.weight.zero_()
            new.bias.copy_(lin.bias)
            new.weight[:, :pos] = lin.weight[:, :pos]
            new.weight[:, pos + n_extra:] = lin.weight[:, pos:]
        model.mlp[0] = new
    ctx_kw = dict(prev=prev, rows_above=rows, M=int(mcfg.get("M", 8)), order=order, planes=planes, nxt=nxt)
    if selfsim:
        ctx_kw["selfsim"] = True
    if hyp:
        ctx_kw["hyp"] = True
    if temporal:
        ctx_kw["temporal"] = temporal
        if trows != (0,):
            ctx_kw["temporal_rows"] = trows
        if int(mcfg.get("temporal_scans", 1)) > 1:      # HB-168: the scan before the previous one too (data side)
            ctx_kw["temporal_scans"] = int(mcfg["temporal_scans"])
        if mcfg.get("prev_dedup", False):                # ANA-0024: the previous scan as its occupied-voxel set
            ctx_kw["prev_dedup"] = True
        if tboth:                                        # HB-173: the rendered previous scan as well
            ctx_kw["temporal_both"] = tboth
        if mcfg.get("temporal_motion", False):           # HB-210: the scans' relative motion as global features
            ctx_kw["temporal_motion"] = True
        if mcfg.get("temporal_consistency", False):      # HB-211: the previous scan's fit at L1 and U
            ctx_kw["temporal_consistency"] = True
        if mcfg.get("temporal_fallback", False):         # HB-213: chain starts predicted from the previous scan
            ctx_kw["temporal_fallback"] = True
    if mcfg.get("lateral", False):
        ctx_kw["lateral"] = True
    if mcfg.get("azpred", "median") != "median":
        ctx_kw["azpred"] = str(mcfg["azpred"])
    if mcfg.get("target", "bins") != "bins":
        ctx_kw["target"] = str(mcfg["target"])
    if mcfg.get("split", "point") != "point":
        ctx_kw["split"] = str(mcfg["split"])
    if mcfg.get("temporal_render", False):
        ctx_kw["temporal_render"] = True
    if int(mcfg.get("sectors", 0)) > 1:
        ctx_kw["sectors"] = int(mcfg["sectors"])
    if mcfg.get("ray_tol") is not None:                  # HB-158: train for the 2 cm condition's ray mode
        ctx_kw["ray_tol"] = float(mcfg["ray_tol"])
    if mcfg.get("bands"):                                # HB-164: laser bands decoded in parallel (starts)
        ctx_kw["bands"] = tuple(int(x) for x in mcfg["bands"])
    if float(mcfg.get("stagger", 0) or 0) > 0:          # HB-179: brick-laid tiles (degrees per band)
        ctx_kw["stagger"] = float(mcfg["stagger"])
    if int(mcfg.get("laser_keep", 1)) > 1:               # HB-163: a sparser sensor (every k-th laser; data only)
        ctx_kw["laser_keep"] = int(mcfg["laser_keep"])
    if mcfg.get("laser_flip"):                           # HB-189: bottom-first (the lasers renumbered; data only)
        ctx_kw["laser_flip"] = True
    if float(mcfg.get("h_off", 0.0)):                     # HB-192: the lasers' horizontal emitter offsets (m)
        ctx_kw["h_off"] = float(mcfg["h_off"])
    if mcfg.get("row_reach") is not None:                # HB-167: rows-above slots at most this far ahead (lead)
        ctx_kw["row_reach"] = int(mcfg["row_reach"])
    if str(mcfg.get("fb_base", "")) == "geo":             # 2026-12-15: the neighbours' own errors, no base model
        ctx_kw["geo_surprise"] = True
    if int(mcfg.get("grid", 0)):                         # HB-166b: the fixed range-image window control
        ctx_kw["grid"] = int(mcfg["grid"])
    if mcfg.get("row_key", "nominal") != "nominal":      # HB-170: the rows-above windows by decoded azimuths
        ctx_kw["row_key"] = str(mcfg["row_key"])
    if mcfg.get("az_feat", "decoded") != "decoded":     # HB-174: the slots' azimuths from the smoothed azimuths
        ctx_kw["az_feat"] = str(mcfg["az_feat"])
    if mcfg.get("grid_src", "decoded") != "decoded":    # HB-166b / HB-174: the grid's columns from the smoothed azimuths
        ctx_kw["grid_src"] = str(mcfg["grid_src"])
    if mcfg.get("grid_prev", "grid") != "grid":          # ANA-0026: the laser's own history from the graph, rows from the grid
        ctx_kw["grid_prev"] = str(mcfg["grid_prev"])
    if float(mcfg.get("head_offsets", 0) or 0) > 0:     # HB-175: the chain heads' azimuth offsets (r_ref, m)
        ctx_kw["head_offsets"] = float(mcfg["head_offsets"])
        if mcfg.get("head_ground"):                      # the step from the laser's ground range (elevation)
            ctx_kw["head_ground"] = True
    if mcfg.get("lat_edge"):                             # HB-176: the codec's lateral escape from the edge classes
        ctx_kw["lat_edge"] = True
    return model, ctx_kw


def load_fb_base(run: str, device):
    """EXP-0157 (HB-114): a trained lattice model whose per-point bits (the surprise of each decoded point) become a
    feature of the neighbour slots. Decodable: a neighbour's bits are known once it is decoded. "geo" (2026-12-15): no
    base model - build_context(geo_surprise=True) appends the neighbours' own prediction errors instead (None here)."""
    if run == "geo":
        return None
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    base, kw = make_model(cfg["model"])
    base.load_state_dict(torch.load(ROOT / "outputs/runs" / run / "ckpt_final.pt", map_location=device)["model"])
    base.to(device).eval()
    for prm in base.parameters():
        prm.requires_grad_(False)
    return base, kw


def with_feedback(ctx: dict, fb, batch: dict | None = None, q: float | None = None, ctx_kw: dict | None = None) -> dict:
    """Append each slot neighbour's bits under the base model (scaled, 0 for invalid slots) to the slot features.
    If the base model's context differs from this model's (EXP-0163), it is built separately from the batch; slots that
    point outside this scan (temporal slots) get 0."""
    if fb is None:
        return ctx
    base, kw = fb
    kw = with_tiling(kw, ctx_kw)                               # 2026-12-14: the main model's cuts apply to the base too
    with torch.no_grad():
        if batch is None or q is None:
            bits = base(ctx).float()                              # legacy (EXP-0157 / 0163 / 0173): true positions
        else:
            # 2026-12-10: the base model's bits of a point from its decoded voxel centre, not the true position - the
            # decoder has only the voxel (the earlier form leaked the neighbours' sub-voxel position). EXP-0182 on.
            dec = dict(batch)
            dec["p"] = (torch.round((batch["p"] * 1000.0 + OFF_MM) / q) * q - OFF_MM) / 1000.0
            bits = base(build_context(dec, q, **kw)).float()
    N = bits.shape[0]
    nb = ctx["nb"]
    inside = nb < N
    bn = bits[nb.clamp(max=N - 1)]
    f = torch.where(ctx["ok"] & inside, (bn / 8.0).clamp(0, 4), torch.zeros_like(bn))
    ctx = dict(ctx)
    ctx["f_slot"] = torch.cat([ctx["f_slot"], f[..., None]], 2)
    return ctx


# HB-181 (2026-12-19): messages on the acquisition graph. A decoded return leaves its posterior over its own range
# components (given its decoded bin) summed per edge type - free, same laser, rows above 1 / 2 / 3, previous scan,
# physical hypotheses - computed by a first pass of the same model without messages (no recursion); the second pass
# reads each slot neighbour's message as 7 more slot features (0 for invalid slots and the previous scan's points).
def with_messages(ctx: dict, model, drop: float = 0.0, gen: torch.Generator | None = None) -> dict:
    """Append each slot neighbour's message (HB-181). Training / estimate (true bins of every row); drop: the share of
    targets whose messages are zeroed (training), so that the first, message-free pass stays in distribution."""
    if not getattr(model, "messages", False):
        return ctx
    N, S = ctx["ok"].shape
    dev = ctx["f_slot"].device
    ctx0 = dict(ctx)
    ctx0["f_slot"] = torch.cat([ctx["f_slot"], torch.zeros(N, S, MSG_G, dtype=ctx["f_slot"].dtype, device=dev)], 2)
    with torch.no_grad():
        r = model.responsibilities(ctx0, msg_groups(model, ctx["slot_kind"]).to(dev)).float()
    nb = ctx["nb"]
    inside = nb < N
    m = r[nb.clamp(max=N - 1)]
    m = torch.where((ctx["ok"] & inside)[..., None], m, torch.zeros_like(m))
    if drop > 0:
        m = m * (torch.rand(N, device=dev, generator=gen) >= drop).to(m.dtype)[:, None, None]
    out = dict(ctx)
    out["f_slot"] = torch.cat([ctx["f_slot"], m], 2)
    return out


def ctx_noise(p: torch.Tensor, ncfg: dict, gen: torch.Generator) -> torch.Tensor:
    """HB-122 ray mode (2026-12-11): the decoder's positions of the points, as the ray mode places them - off the true
    point by up to +-radial (m) along the sensor ray and +-lateral (m) horizontally across it, uniformly."""
    r = p.norm(dim=1, keepdim=True).clamp_min(1e-6)
    u = p / r
    eh = torch.stack([-u[:, 1], u[:, 0], torch.zeros_like(u[:, 0])], 1)
    eh = eh / eh.norm(dim=1, keepdim=True).clamp_min(1e-9)
    a = (torch.rand(p.shape[0], 1, generator=gen, device=p.device, dtype=p.dtype) * 2 - 1) * float(ncfg.get("radial", 0.0))
    b = (torch.rand(p.shape[0], 1, generator=gen, device=p.device, dtype=p.dtype) * 2 - 1) * float(ncfg.get("lateral", 0.0))
    return p + a * u + b * eh


def frames_for(files: list[str], ctx_kw: dict, prev_back: str = "sweep", prev_pose: str = "ego"):
    """The lattice dataset of the files: KITTI (LatticeFrames) or nuScenes keyframes (ADR-0016,
    pcc.lattice.data_nuscenes: mirrored, laser 0 = the highest ring, side-information times)."""
    if files and files[0].endswith(".pcd.bin"):
        from pcc.lattice.data_nuscenes import NuScenesLatticeFrames
        assert int(ctx_kw.get("temporal_scans", 1)) == 1, "nuScenes: one previous sweep"
        return NuScenesLatticeFrames(files, temporal=ctx_kw.get("temporal", 0) > 0,       # HB-154: previous sweep
                                     prev_back=prev_back, prev_pose=prev_pose)             # ("keyframe": 2 Hz)
    return LatticeFrames(files, temporal=ctx_kw.get("temporal", 0) > 0, scans=int(ctx_kw.get("temporal_scans", 1)),
                         laser_keep=int(ctx_kw.get("laser_keep", 1)), laser_flip=bool(ctx_kw.get("laser_flip", False)),
                         h_off=float(ctx_kw.get("h_off", 0.0)))


@torch.no_grad()
def evaluate(model, ctx_kw, files, posqs, device, fb=None, prev_back: str = "sweep", prev_pose: str = "ego") -> dict:
    """Mean bits per point at each posQ. Frames are read one at a time (all rates per frame; 2026-12-09: holding the
    2,045 test frames at once took 29.6 GB of RAM in EXP-0169); results are identical to the earlier per-rate loop."""
    model.eval()
    ds = frames_for(files, ctx_kw, prev_back, prev_pose)
    per = {q: [] for q in posqs}
    parts = {q: [] for q in posqs}
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            bd = {k: v.to(device) for k, v in b.items()}
            for q in posqs:
                per[q].append(float(model(with_messages(with_feedback(build_context(bd, q, **ctx_kw), fb, bd, q, ctx_kw),
                                                        model)).mean()))
                if getattr(model, "last_parts", None) is not None:
                    parts[q].append([float(x.mean()) for x in model.last_parts])
    out = {}
    for q in posqs:
        out[f"{q:g}"] = dict(bits=float(np.mean(per[q])), per_frame=per[q])
        if parts[q]:
            out[f"{q:g}"]["range_bits"], out[f"{q:g}"]["lateral_bits"] = [float(v) for v in np.mean(parts[q], 0)]
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-tag", default="final", help="eval-only output: eval_<tag>.json (keeps eval_final.json)")
    ap.add_argument("--emb-stride", type=int, default=1,
                    help="eval-only, HB-163 transfer (2026-12-19): with model.laser_keep=k, laser j of the thinned scan "
                         "is the trained model's laser j*k - use that laser's embedding (default 1: no remapping)")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--device", default="cuda", help="cpu for smoke tests while the GPU is busy")
    ap.add_argument("--set", nargs="*", default=[], help="overrides a.b=value (YAML values)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for kv in args.set:
        k, v = kv.split("=", 1)
        d = cfg
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d.setdefault(kk, {})
        d[ks[-1]] = yaml.safe_load(v)
    exp = cfg["exp_id"]
    out_dir = ROOT / "outputs" / "runs" / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = args.device
    dcfg, tcfg = cfg["data"], cfg["train"]
    if str(dcfg.get("poses", "gt")) == "est":
        # HB-212 (2026-12-21): the KITTI relative poses from the encoder's ICP (outputs/cache/est_relpose, as on the
        # test sequences) instead of the benchmark's ground truth, for training and evaluation (pcc.lattice.data.rel_pose
        # reads PCC_POSES; the data loader's workers inherit it). On 08 the ICP poses gave the larger inter gain.
        os.environ["PCC_POSES"] = "est"
        if dcfg.get("dataset", "semantickitti") != "nuscenes" and not args.eval_only:
            # every training sequence needs the ICP poses of every frame (estimate_relposes.py --stride 1), or its
            # frames would silently train without a previous scan
            for sq in SEQS[dcfg["train_seqs"]]:
                fz = ROOT / "outputs" / "cache" / "est_relpose" / f"{sq}.npz"
                nfr = len(list((ROOT / dcfg.get("root", "data/semantickitti") / "sequences" / sq / "velodyne").glob("*.bin")))
                assert fz.exists() and len(np.load(fz)["idx"]) >= nfr - 1, f"data.poses est: ICP poses of {sq} incomplete"
    root = ROOT / dcfg.get("root", "data/semantickitti")
    if dcfg.get("dataset", "semantickitti") == "nuscenes":            # ADR-0016: keyframes of the official splits
        from pcc.data import nuscenes
        train_files = nuscenes.split_files(ROOT / "data/nuscenes", dcfg.get("train_split", "train"), True,
                                           int(dcfg.get("train_stride", 1)))
        vs = dcfg.get("val_split", "val")
        val_files = nuscenes.split_files(ROOT / ("data/nuscenes_test" if vs == "test" else "data/nuscenes"), vs, True,
                                         int(dcfg.get("val_stride", 20)))
        val_files = val_files[: int(dcfg.get("val_max_frames", 100000))]
        ana_files = val_files[:10]
    else:
        train_files = lidar.semantickitti_files(root, SEQS[dcfg["train_seqs"]], int(dcfg.get("train_stride", 1)))
        n_all = len(train_files)
        train_files = full_lattice_only(train_files)
        print(f"[lattice] training scans with all 64 lasers recovered: {len(train_files)} of {n_all}", flush=True)
        # val_root / a list of val_seqs (2026-12-16): e.g. KITTI-360 in the KITTI layout for the final confirmation
        # (--eval-only --set data.val_root=data/kitti360_seq "data.val_seqs=[k3_0003, k3_0007, k3_0010]")
        vs_ = dcfg["val_seqs"]
        val_files = lidar.semantickitti_files(ROOT / dcfg.get("val_root", dcfg.get("root", "data/semantickitti")),
                                              SEQS[vs_] if isinstance(vs_, str) else [str(x) for x in vs_],
                                              int(dcfg.get("val_stride", 10)))
        val_files = val_files[: int(dcfg.get("val_max_frames", 200))]
        ana_files = lidar.semantickitti_files(root, ["08"], 400)[:10]      # the 10 frames of ANA-0009 / ANA-0010
    model, ctx_kw = make_model(cfg["model"])
    mcfg_msg_drop = float(cfg["model"].get("msg_drop", 0.25)) if cfg["model"].get("messages") else 0.0   # HB-181
    if cfg["model"].get("init_from") and not args.eval_only:     # fine-tuning (2026-12-11)
        src = ROOT / "outputs/runs" / str(cfg["model"]["init_from"]) / "ckpt_final.pt"
        model.load_state_dict(torch.load(src, map_location="cpu")["model"])
        print(f"[lattice] initialised from {src}", flush=True)
    model.to(device)
    model.ckpt_trunk = bool(tcfg.get("checkpoint_trunk", False))   # EXP-0283 / 0284: recompute the trunk in backward
    if model.ckpt_trunk:
        print("[lattice] trunk activation checkpointing on (the same computation, less memory)", flush=True)
    fb = None
    if cfg["model"].get("fb_base"):
        fb = load_fb_base(str(cfg["model"]["fb_base"]), device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[lattice] {exp}: {n_params / 1e6:.2f}M params, slots {ctx_kw}, {len(train_files)} train / {len(val_files)} val",
          flush=True)
    val_posq = [float(q) for q in cfg.get("val", {}).get("posq", [4, 16, 64])]
    ckpt = out_dir / "ckpt_final.pt"
    if args.eval_only:
        model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
        if args.emb_stride > 1:
            w = model.emb.weight.data
            n = (w.shape[0] - 1) // args.emb_stride
            w[:n] = w[::args.emb_stride][:n].clone()          # row j <- the trained row j * stride
            print(f"[lattice] laser embedding remapped: row j <- row {args.emb_stride} j (j < {n})", flush=True)
        pb = str(dcfg.get("prev_back", "sweep"))     # nuScenes: "keyframe" = the previous keyframe (2 Hz analysis)
        po = str(dcfg.get("prev_pose", "ego"))       # nuScenes: "icp" = the encoder's ICP poses (robustness)
        res = dict(val=evaluate(model, ctx_kw, val_files, val_posq, device, fb, pb, po),
                   ana10=evaluate(model, ctx_kw, ana_files, val_posq, device, fb, pb, po))
        print(json.dumps({k: {q: v["bits"] for q, v in r.items()} for k, r in res.items()}), flush=True)
        (out_dir / f"eval_{args.eval_tag}.json").write_text(json.dumps(res, indent=1))
        return

    run = init_wandb(exp, job_type="train", group=cfg.get("group"), tags=cfg.get("tags"),
                     notes=cfg.get("description"), config=dict(cfg, n_params=n_params), enabled=not args.no_wandb)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = torch.utils.data.DataLoader(frames_for(train_files, ctx_kw),
                                         batch_size=int(tcfg.get("batch_frames", 4)),
                                         shuffle=True, generator=g, num_workers=int(dcfg.get("num_workers", 4)),
                                         collate_fn=collate, drop_last=True, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg.get("lr", 1e-3)), weight_decay=float(tcfg.get("wd", 1e-4)))
    max_steps = int(tcfg["max_steps"])
    warm = int(tcfg.get("warmup", 500))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, max_steps) / max_steps))))
    posq_train = [float(q) for q in tcfg.get("posq", [4, 16, 64])]
    prng = random.Random(seed + 1)
    noise_cfg = tcfg.get("ctx_noise")
    gnoise = torch.Generator(device=device)
    gnoise.manual_seed(seed + 2)
    gmsg = torch.Generator(device=device)                 # HB-181: the messages' dropout
    gmsg.manual_seed(seed + 3)
    log_every, val_every = int(tcfg.get("log_every", 100)), int(tcfg.get("val_every", 5000))
    ema = {}
    step, t0 = 0, time.time()
    history = []
    last_eval = None
    while step < max_steps:
        for batch in loader:
            q = prng.choice(posq_train)
            bd = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            if noise_cfg:                                        # HB-122 ray mode: decoded positions off the true ones
                bd["p_dec"] = ctx_noise(bd["p"], noise_cfg, gnoise)
            ctx = with_feedback(build_context(bd, q, **ctx_kw), fb, bd, q, ctx_kw)
            ctx = with_messages(ctx, model, float(mcfg_msg_drop), gmsg)     # HB-181 (no-op without messages)
            bits = model(ctx)
            loss = bits.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            key = f"{q:g}"
            ema[key] = float(loss) if key not in ema else 0.98 * ema[key] + 0.02 * float(loss)
            if step % log_every == 0:
                print(f"[lattice] step {step} posQ {q:g} bits {float(loss):.4f} ema " +
                      " ".join(f"q{k}:{v:.3f}" for k, v in sorted(ema.items(), key=lambda kv: float(kv[0]))) +
                      f" lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.3f}s/step", flush=True)
                if run:
                    run.log({f"train/bits_q{k}": v for k, v in ema.items()} | {"lr": sched.get_last_lr()[0]}, step=step)
            if step % val_every == 0 or step == max_steps:
                if step == max_steps:                   # keep the trained weights even if the evaluation fails
                    torch.save(dict(model=model.state_dict(), step=step, cfg=cfg), ckpt)
                res = evaluate(model, ctx_kw, val_files, val_posq, device, fb)
                ana = evaluate(model, ctx_kw, ana_files, val_posq, device, fb)
                msg = " ".join(f"q{k}: {v['bits']:.4f}" for k, v in res.items())
                print(f"[lattice] val step {step}: {msg} | ana10 " + " ".join(f"q{k}: {v['bits']:.4f}" for k, v in ana.items()), flush=True)
                history.append(dict(step=step, val={k: v["bits"] for k, v in res.items()}, ana10={k: v["bits"] for k, v in ana.items()}))
                last_eval = (res, ana)
                if run:
                    run.log({f"val/bits_q{k}": v["bits"] for k, v in res.items()} |
                            {f"ana10/bits_q{k}": v["bits"] for k, v in ana.items()}, step=step)
                torch.save(dict(model=model.state_dict(), step=step, cfg=cfg), out_dir / "ckpt_last.pt")
                (out_dir / "history.json").write_text(json.dumps(history, indent=1))
            if step >= max_steps:
                break
    torch.save(dict(model=model.state_dict(), step=step, cfg=cfg), ckpt)
    if history and history[-1]["step"] == step:      # evaluated at the last step already: the same weights
        res = dict(val=last_eval[0], ana10=last_eval[1])
    else:
        res = dict(val=evaluate(model, ctx_kw, val_files, val_posq, device, fb),
                   ana10=evaluate(model, ctx_kw, ana_files, val_posq, device, fb))
    (out_dir / "eval_final.json").write_text(json.dumps(res, indent=1))
    if run:
        run.summary.update({f"final/val_bits_q{k}": v["bits"] for k, v in res["val"].items()})
        run.finish()


if __name__ == "__main__":
    main()
