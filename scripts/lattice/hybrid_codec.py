"""HB-199 (2026-12-19): real bitstreams of the laser-split hybrid - the top L lasers by the lattice coder, the rest by
AnyPcc + cone (upstream's reference coder with the cone prior, as scripts/anypcc/real_cone.py), the decoder's voxel set
the union of both parts.

Container: b"HYB1" + L (uint8) + the lattice stream's length (uint32) [+ with L = 255 (HB-200's per-sector split): the
count of turned lasers (uint8) and their indices (uint8 each)] + the lattice stream + the octree stream.
  * HB-200's rows start at their first lattice return (th0 moved by its units). A row moved past +pi (KITTI's rows start
    near 0 rad and run a full turn) wraps in the header's int16 code to -pi..0, a turn below its neighbours' unwrapped
    azimuths, and the rows-above windows lost it (2026-12-20, ANA-0025 7: 08/000480 lattice part +8% / +15% over its
    estimate at posQ 32 / 64; 6 of 102 dev frame-rates). Fix (before any test value): the container lists those lasers
    and both sides add one turn to their dequantised start azimuth and start units (turned(): codec.FrameState and
    codec.start_units wrapped while the part is coded, this process only).
  * The lattice stream (pcc.lattice.codec.encode(side_all=...)) carries every laser's side information (n_k = 0 below L),
    so the octree part needs none of its own: both sides build its cone prior from the lattice header's dequantised
    cones and motion (the decoder's values, also on the encoder side).
  * The octree part codes the voxels of the returns of lasers >= L at the same posQ (on the same +2^17 mm grid).
Checks per frame: the lattice part decodes to its voxels in order, the octree part decodes to its voxel set, and the
union equals the scan's voxel set. Bytes per part against the estimates (the lattice model's bits on the top L lasers +
their steps; UCMCone's bits on the lower part with the same side information).

  python scripts/lattice/hybrid_codec.py --run EXP-0254 --frames 000000 001400 002800 --posq 32 64 \
      --L-from outputs/runs/ANA-HB199/best_L_EXP-0254_s20.json --kw '{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}' \
      --free --out outputs/runs/ANA-HB199/real_hybrid_0254.json
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
sys.path.insert(0, str(ROOT / "third_party" / "AnyPcc" / "src"))
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import UNIT, build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import load_config, make_model, with_feedback, with_messages  # noqa: E402

OFF = 131072.0
MAGIC = b"HYB1"
TURN_UNITS = int(round(2 * math.pi / UNIT))       # 4,000 units per turn


class turned:
    """While the lattice part is coded (encode or decode): the lasers in `lasers` get one turn (2 pi, 4,000 units)
    added to their dequantised start azimuth and start units - codec.FrameState and codec.start_units wrapped, restored
    on exit (this process only; nothing changes for an empty set)."""

    def __init__(self, lasers):
        self.lasers = sorted(int(k) for k in lasers)

    def __enter__(self):
        self.fs, self.su = codec.FrameState, codec.start_units
        if not self.lasers:
            return self
        lasers, base_fs, base_su = self.lasers, self.fs, self.su

        class TurnState(base_fs):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                for k in lasers:
                    if k < self.K:
                        self.th0[k] += 2 * math.pi
                un = UNIT if self.unit is None else self.unit
                self.nom = [self.th0[k] + un * self.u[k] for k in range(self.K)]
                self.nom_flat = np.concatenate(self.nom) if int(self.off[-1]) else np.zeros(0)

        def start_units(th0_codes):
            a0 = base_su(th0_codes)
            return [x + (TURN_UNITS if k in lasers else 0) for k, x in enumerate(a0)]

        codec.FrameState, codec.start_units = TurnState, start_units
        return self

    def __exit__(self, *exc):
        codec.FrameState, codec.start_units = self.fs, self.su
        return False


def turn_bytes(lasers) -> bytes:
    ls = sorted(int(k) for k in lasers)
    return struct.pack(f"<B{len(ls)}B", len(ls), *ls)


def rebase_rows(bt: dict, side_all: dict):
    """HB-200: each laser's first kept return becomes its row's start (u from 0, th0 moved by the same units) ->
    (the part with re-based units, the side information with the moved start azimuths, the lasers moved past +pi)."""
    lt, ut = bt["laser"].numpy(), bt["u"].numpy().copy()
    th0n = np.asarray(side_all["th0"], dtype=np.float64).copy()
    turn = []
    for k in range(len(th0n)):
        ik = np.where(lt == k)[0]
        if len(ik) and ut[ik[0]] != 0:
            moved = th0n[k] + ut[ik[0]] * UNIT
            th0n[k] = float(np.angle(np.exp(1j * moved)))
            if moved > math.pi:
                turn.append(k)
            ut[ik] -= ut[ik[0]]
    return dict(bt, u=torch.from_numpy(ut).to(bt["u"].dtype)), dict(side_all, th0=th0n), turn


def parse_turn(data: bytes, off: int = 0) -> tuple[list[int], int]:
    """-> the turned lasers and the offset after the list."""
    n = data[off]
    return list(data[off + 1:off + 1 + n]), off + 1 + n


def octree_coder(weights: str, cone_max_mm: float, prev: str | None = None, max_prev_mm: float = 512.0):
    """The reference coder with the cone prior (real_cone.py's ConeTarget; with prev, the previous-scan prior of the
    inter octree 0203) and the estimate model (UCMCone). max_prev_mm: the largest node with the prior's features (HB-207's
    lattice-conditioned octree, EXP-0262: 4096)."""
    from coder.coder_intra import AnyPcc_CoderIntra
    from real_cone import CKPT, ConeTarget
    from pcc.anypcc.model import UCMCone
    from pcc.models.context.prev import N_FEAT as PREV_FEAT
    sd = torch.load(ROOT / weights, map_location="cpu")
    coder = AnyPcc_CoderIntra(model_path=str(CKPT), device="cuda:0", channels=64, kernel_size=5, posQ=1,
                              preprocess_scale=1.0, preprocess_shift=0.0, is_data_pre_quantized=True)
    coder.model.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("cone_mlp.", "prev_mlp.", "lat_mlp."))})
    hidden = sd["cone_mlp.0.weight"].shape[0]
    cone_mlp = nn.Sequential(nn.Linear(18, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 64))
    cone_mlp.load_state_dict({k[len("cone_mlp."):]: v for k, v in sd.items() if k.startswith("cone_mlp.")})
    prev_mlp = None
    if prev:
        d_prev = 2 * PREV_FEAT if prev == "both" else PREV_FEAT
        prev_mlp = nn.Sequential(nn.Linear(d_prev, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 64))
        prev_mlp.load_state_dict({k[len("prev_mlp."):]: v for k, v in sd.items() if k.startswith("prev_mlp.")})
        prev_mlp = prev_mlp.cuda().eval()
    lat_mlp = None
    if "lat_mlp.0.weight" in sd:                 # HB-207: the lattice part's pathway (UCMCone lat)
        lat_mlp = nn.Sequential(nn.Linear(PREV_FEAT, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                nn.Linear(hidden, 64))
        lat_mlp.load_state_dict({k[len("lat_mlp."):]: v for k, v in sd.items() if k.startswith("lat_mlp.")})
        lat_mlp = lat_mlp.cuda().eval()
    wrap = ConeTarget(coder.model.target_resnet, cone_mlp.cuda().eval(), max_node_mm=cone_max_mm, prev_mlp=prev_mlp,
                      prev=prev, max_prev_mm=max_prev_mm, lat_mlp=lat_mlp).cuda()
    coder.model.target_resnet = wrap
    coder.model.eval()
    coder._model_path = None
    est = UCMCone(64, 5, device="cuda", cone=True, max_node_mm=cone_max_mm, prev=prev, max_prev_mm=max_prev_mm,
                  lat=lat_mlp is not None)
    est.load_state_dict(sd)
    est.eval()
    return coder, wrap, est


def anypcc_framing(s: bytes) -> int:
    """The bytes of upstream's AnyPcc stream outside its arithmetic-coded sub-streams (coder_intra.compress): posQ (2),
    use_tuned (1), net_bits (8), the tuned parameters' length (4) and bytes, num_layers (1), the base nodes' count (1),
    coordinates (3 each) and occupancy (1 each), the sub-streams' count (2) and a 4-byte length per sub-stream."""
    (tl,) = struct.unpack_from("<I", s, 11)
    off = 15 + tl
    base_len = s[off + 1]
    off += 2 + 4 * base_len
    (n_sub,) = struct.unpack_from("<H", s, off)
    return off + 2 + 4 * n_sub


PREV_KEYS = ("pp", "fid_pp")      # the previous scan's arrays (inter): never cut, even if as long as the frame


def subset(b: dict, keep: torch.Tensor) -> dict:
    """The frame's returns where keep (the previous scan stays whole: the decoder has all of it)."""
    return {k: (v[keep] if torch.is_tensor(v) and k not in PREV_KEYS and v.shape[:1] == keep.shape else v)
            for k, v in b.items()}


def side_sensor(side: dict, inter: dict | None = None) -> dict:
    """The octree's cone-prior side information from the lattice header (as the decoder has it); inter: dict(T, ref,
    prev_side, posq) - the relative pose of the lattice stream, the previous scan's voxels at posq and the previous
    frame's side state (as real_cone.py --prev with the written side information)."""
    s = dict(m=np.asarray(side["m"], dtype=np.float64), a=np.asarray(side["a"], dtype=np.float64),
             c=np.asarray(side["c"], dtype=np.float64), rot=0.0, valid=True)
    if inter is None:
        return s
    from pcc.anypcc import side as side_io
    return side_io.model_sensor(dict(s), inter["T"], inter["ref"], inter["prev_side"], inter["posq"])


def base_row(a, model, kw, fb, coder, wrap, est_model, b, side_all, side_state, vin, q, fr, rows, inter=None,
             sq=None):
    """The current system's parts in real bytes on the same frame and rate: the lattice alone (the whole frame, the
    same container and encoder settings; encode only - the full-frame codec is checked elsewhere) and the octree alone
    (all voxels, decoded and checked), the octree charged the same side information as the hybrid (the lattice
    header; side_state = the decoder's side information from the hybrid's lattice part, which carries every laser's
    cones and the motion exactly as the full-frame header does)."""
    t0 = time.perf_counter()
    s_full, se = codec.encode(model, kw, b, q, fb, free=a.free, lead=a.lead, device=a.device, side_all=side_all)
    enc_full = time.perf_counter() - t0
    wrap.posq = float(q)
    wrap.sensor = side_sensor(side_state, inter)
    s_oct, _ = coder.compress(vin.astype(np.float32), return_metadata=True)
    dec_o, _ = coder.decompress(s_oct)
    dec_o = np.unique(np.round(np.asarray(dec_o)).astype(np.int64), axis=0)
    oct_ok = dec_o.shape == vin.shape and bool((dec_o == vin).all())
    with torch.no_grad():
        from torchsparse import SparseTensor
        C = torch.from_numpy(np.concatenate([np.zeros((len(vin), 1), dtype=np.int64), vin], 1).astype(np.int32))
        x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
        est_oct = float(est_model(x, sensor=wrap.sensor, posq=q, return_bits=True))
    n = len(b["p"])
    r = dict(run=a.run, frame=fr, seq=sq or a.seq, posq=q, L="base", n=n, lattice_alone_bpp=8.0 * len(s_full) / n,
             octree_alone_bpp=8.0 * (len(s_oct) + se["header_bytes"]) / n, octree_alone_ok=oct_ok,
             est_octree_alone_bpp=est_oct / n, real_octree_alone_payload_bpp=8.0 * len(s_oct) / n,
             octree_alone_framing_bytes=anypcc_framing(s_oct),
             est_lattice_alone_bpp=sum(se["est_bits"].values()) / n,
             lat_header_bytes=se["header_bytes"], enc_lat_full_s=enc_full, free=a.free)
    rows.append(r)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0254")
    ap.add_argument("--seq", default="08")
    ap.add_argument("--frames", nargs="+", default=["000000", "001400", "002800"])
    ap.add_argument("--posq", type=float, nargs="+", default=[32.0, 64.0])
    ap.add_argument("--L", type=int, nargs="*", default=None, help="fixed splits (else --L-from)")
    ap.add_argument("--L-from", default=None, help="JSON {file: {posq: L}} - the encoder's choice from the estimates")
    ap.add_argument("--weights", default="outputs/runs/EXP-0202/model_final.pt")
    ap.add_argument("--cone-max-mm", type=float, default=512.0)
    ap.add_argument("--kw", default='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}')
    ap.add_argument("--free", action="store_true")
    ap.add_argument("--lead", type=int, default=None, help="the tiled configurations' lead (real_codec.py --lead)")
    ap.add_argument("--prev", default=None, choices=["raw", "render", "both"],
                    help="the inter octree (0203: both) - the reference is the whole previous scan")
    ap.add_argument("--files", nargs="*", default=None, help="scan files instead of --seq / --frames")
    ap.add_argument("--sector-choice", default=None,
                    help="HB-200: JSON {file: {'<posq>_<n_sec>': {'Ls': [...]}}} (laser_split_sectors.py) - the lattice "
                         "part is the returns of laser < L of their azimuth sector (rows with gaps; no extra side "
                         "information: the decoder decodes each laser's count, the gaps are steps)")
    ap.add_argument("--n-sec", type=int, default=16)
    ap.add_argument("--interior", action="store_true",
                    help="with --L-from: where the choice is L = 0 / 64 (one part only), the best split with both parts")
    ap.add_argument("--baselines", action="store_true",
                    help="also the current system's real bytes per frame and rate: the octree alone (all voxels + the "
                         "same side information) and the lattice alone (the whole frame, the same encoder settings)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    kw = dict(kw, **json.loads(a.kw))
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = None
    if cfg["model"].get("fb_base"):
        from train_lattice import load_fb_base
        fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu")
    coder, wrap, est_model = octree_coder(a.weights, a.cone_max_mm, a.prev)
    Lmap = json.loads(Path(ROOT / a.L_from).read_text()) if a.L_from else {}
    Smap = json.loads(Path(ROOT / a.sector_choice).read_text()) if a.sector_choice else {}
    files = [str(x if Path(x).is_absolute() else ROOT / x) for x in a.files] if a.files else \
        [str(ROOT / f"data/semantickitti/sequences/{a.seq}/velodyne/{fr}.bin") for fr in a.frames]
    rows = []
    for q in a.posq:
        for f in files:
            fr = Path(f).stem
            b = collate([LatticeFrames([f], temporal=bool(kw.get("temporal")), h_off=float(kw.get("h_off", 0.0)))[0]])
            inter, pv = None, None
            if kw.get("temporal") and len(b["pp"]):    # inter: the previous scan as the decoder has it (same posQ)
                from pcc.anypcc import side as side_io
                from pcc.lattice.data import sensor_for
                pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64)
                prev_f = str(Path(f).with_name(f"{int(Path(f).stem) - 1:06d}.bin"))
                inter = dict(T=codec.pose_side(b["T"].numpy()[0])[1], ref=np.unique(pv, axis=0) if a.prev else None,
                             prev_side=side_io.side_state(sensor_for(prev_f, 0.0)), posq=float(q))
            laser = b["laser"].numpy()
            K = int(laser.max()) + 1
            idx = [np.where(laser == k)[0] for k in range(K)]
            side_all = {k_: np.array([b[k_].numpy()[ix[0]] for ix in idx]) for k_ in ("th0", "a", "c")}
            vin = np.unique(np.round((b["p"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
            if a.sector_choice:
                key = f"{q:g}_{a.n_sec}"
                if key not in Smap.get(f, {}):            # no hybrid configuration with both parts for this frame
                    continue
                Ls = [("sec", Smap[f][key]["Ls"])]
            elif a.L:
                Ls = a.L
            else:
                Ls = [int(Lmap[f][f"{q:g}"])]
                if Ls[0] in (0, K) and a.interior:
                    Ls = [int(Lmap[f][f"{q:g}_interior"])]
            side_state = None
            for L in Ls:
                ckw = {k_: v for k_, v in kw.items() if k_ not in ("lat_edge", "lat_canon", "lat_canon_rng", "lat_canon_tau", "units", "hdr_table")}
                side_l = side_all
                if isinstance(L, tuple):                  # HB-200: the per-sector split (rows with gaps)
                    Lsec = np.array(L[1])
                    pp = b["p"].numpy()
                    bins = np.clip(((np.arctan2(pp[:, 1], pp[:, 0]) + math.pi) / (2 * math.pi) * 32).astype(np.int64),
                                   0, 31)
                    keep = torch.from_numpy(laser < Lsec[bins // (32 // len(Lsec))])
                    L = 255                               # the container's mark of a free subset
                    bt = subset(b, keep)
                    with torch.no_grad():                 # the estimate on the lattice part's own context (gaps)
                        ctx = build_context(bt, q, **ckw)
                        if fb is not None:
                            ctx = with_feedback(ctx, fb, bt, q, kw)
                        est_lat_model = float(model(with_messages(ctx, model)).double().sum())
                    bt, side_l, turn = rebase_rows(bt, side_all)
                else:
                    assert 0 < L < K, "the hybrid needs both parts (L = 0 / 64 are the octree / lattice alone)"
                    turn = None
                    keep = b["laser"] < L
                    bt = subset(b, keep)
                    with torch.no_grad():                 # the lattice part's estimate (top L lasers, full-frame context)
                        ctx = build_context(b, q, **ckw)
                        if fb is not None:
                            ctx = with_feedback(ctx, fb, b, q, kw)
                        bits = model(with_messages(ctx, model)).double().numpy()
                    est_lat_model = float(bits[keep.numpy()].sum())
                t0 = time.perf_counter()
                with turned(turn or []):
                    s_lat, se = codec.encode(model, kw, bt, q, fb, free=a.free, lead=a.lead, device=a.device,
                                             side_all=side_l)
                enc_lat = time.perf_counter() - t0
                turn_dec = parse_turn(turn_bytes(turn))[0] if turn is not None else []   # the decoder's list (container)
                with turned(turn_dec):
                    vox_l, sd = codec.decode(model, kw, s_lat, fb, lead=a.lead, device=a.device, prev_vox=pv)
                side_state = sd["side"]
                v_l_in = np.round((bt["p"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64)
                u_dec, u_in = np.unique(vox_l, axis=0), np.unique(v_l_in, axis=0)   # the set (free: duplicates may move)
                lat_ok = vox_l.shape == v_l_in.shape and u_dec.shape == u_in.shape and bool((u_dec == u_in).all())
                # the octree part with the decoder's side information
                wrap.posq = float(q)
                wrap.sensor = side_sensor(sd["side"], inter)
                low = b["p"].numpy()[~keep.numpy()]
                v_o = np.unique(np.round((low * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
                t0 = time.perf_counter()
                s_oct, _ = coder.compress(v_o.astype(np.float32), return_metadata=True)
                enc_oct = time.perf_counter() - t0
                dec_o, _ = coder.decompress(s_oct)
                dec_o = np.unique(np.round(np.asarray(dec_o)).astype(np.int64), axis=0)
                oct_ok = dec_o.shape == v_o.shape and bool((dec_o == v_o).all())
                with torch.no_grad():
                    from torchsparse import SparseTensor
                    C = torch.from_numpy(np.concatenate([np.zeros((len(v_o), 1), dtype=np.int64), v_o], 1).astype(np.int32))
                    x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
                    est_oct = float(est_model(x, sensor=wrap.sensor, posq=q, return_bits=True))
                union = np.unique(np.concatenate([vox_l, dec_o]), axis=0)
                lossless = bool(lat_ok and oct_ok and union.shape == vin.shape and (union == vin).all())
                stream = MAGIC + struct.pack("<BI", L, len(s_lat)) + (turn_bytes(turn) if turn is not None else b"") \
                    + s_lat + s_oct
                n = len(b["p"])
                r = dict(run=a.run, frame=fr, seq=Path(f).parts[-3], posq=q, L=L, n=n, lossless=lossless, lat_ok=lat_ok,
                         oct_ok=oct_ok,
                         bpp=8.0 * len(stream) / n, lat_bytes=len(s_lat), oct_bytes=len(s_oct),
                         lat_header_bytes=se["header_bytes"], est_lat_model_bpp=est_lat_model / n,
                         est_steps_bpp=se["est_bits"].get("steps", 0.0) / n,
                         real_lat_payload_bpp=8.0 * (len(s_lat) - se["header_bytes"]) / n,
                         est_oct_bpp=est_oct / n, real_oct_bpp=8.0 * len(s_oct) / n,
                         oct_framing_bytes=anypcc_framing(s_oct),
                         real_oct_coded_bpp=8.0 * (len(s_oct) - anypcc_framing(s_oct)) / n,
                         enc_lat_s=enc_lat, dec_lat_s=sd["dec_s"], enc_oct_s=enc_oct, free=a.free,
                         turned=list(turn) if turn is not None else None,
                         container_bytes=len(stream) - len(s_lat) - len(s_oct))
                rows.append(r)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
                Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(ROOT / a.out).write_text(json.dumps(rows, indent=1))
            if a.baselines and side_state is not None:
                base_row(a, model, kw, fb, coder, wrap, est_model, b, side_all, side_state, vin, q, fr, rows, inter,
                         Path(f).parts[-3])
                Path(ROOT / a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
