"""EXP-0167: the lattice codec decodes exactly what it encoded (small crop of a scan, fast)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))


@pytest.mark.parametrize("run", ["EXP-0161", "EXP-0173"])
@pytest.mark.parametrize("posq", [64.0, 4.0])
def test_roundtrip_crop(posq, run):
    """EXP-0173 (2026-12-10): physical-hypothesis components and the neighbour-surprise feature (the base model's bits
    of each decoded point, stored as it is decoded)."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, load_fb_base, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 300)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    stream, _ = codec.encode(model, kw, b, posq, fb)
    vox, _ = codec.decode(model, kw, stream, fb)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape
    assert (vox == vin).all()          # same order (laser by laser, native order) and same voxels


@pytest.mark.parametrize("posq", [64.0, 16.0])
def test_roundtrip_crop_free(posq, run="EXP-0161"):
    """HB-144 (2026-12-10): with the encoder's symbol choices the same decoder returns the same voxel set (returns may
    land in other voxels of the set; every voxel keeps one) and the stream is not longer."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 300)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    s0, _ = codec.encode(model, kw, b, posq)
    s1, st = codec.encode(model, kw, b, posq, free=True)
    vox, _ = codec.decode(model, kw, s1)
    vin = np.unique(np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64), axis=0)
    vout = np.unique(vox, axis=0)
    assert vout.shape == vin.shape and (vout == vin).all()
    assert len(s1) <= len(s0)
    assert st["moved"] + st["resplit"] > 0


@pytest.mark.parametrize("posq", [64.0, 4.0])
def test_roundtrip_crop_center_split(posq, run="EXP-0161"):
    """HB-145 (2026-12-10): the voxel-centre split (one (ray voxel, lateral) pair per voxel) decodes every return to its
    voxel, in order (here with a model trained on the point split - the stream is valid either way)."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    kw = dict(kw, split="center")
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 300)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    stream, _ = codec.encode(model, kw, b, posq)
    vox, _ = codec.decode(model, kw, stream)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()


@pytest.mark.parametrize("mode,rng,tau", [(1, 0, 0.0), (1, 2, 0.0), (2, 0, 0.0), (2, 2, 0.0), (2, 0, 0.2)])
@pytest.mark.parametrize("posq", [64.0, 4.0])
def test_roundtrip_crop_canon(posq, mode, rng, tau, run="EXP-0255"):
    """HB-221 (2026-12-23): renormalising the lateral classes over the canonical codes (lat_canon) decodes every return
    to its voxel in order (plain) and the same voxel set (with the encoder's choices, now canonical only); every true
    code is canonical under the mask, and the plain stream is not longer than without it."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    kw = dict(kw, lat_edge=True)
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f], h_off=float(kw.get("h_off", 0.0)))[0]])          # 0255: h_off (HB-192)
    keep = (b["laser"] < 6) & (b["u"] < 300)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    kc = dict(kw, lat_canon=mode, lat_canon_rng=rng, lat_canon_tau=tau)   # mode 1 centre / 2 ray first (tau: chords)
    s0, _ = codec.encode(model, kw, b, posq)
    s1, st1 = codec.encode(model, kc, b, posq)
    assert st1.get("canon_miss", -1) == 0
    vox, _ = codec.decode(model, kc, s1)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    if mode == 1:                      # mode 2 sends other names than the model was trained on (may be longer)
        assert len(s1) <= len(s0)
    s2, st2 = codec.encode(model, kc, b, posq, free=True)
    assert st2["resplit"] == 0
    vox2, _ = codec.decode(model, kc, s2)
    vu = np.unique(vin, axis=0)
    vo = np.unique(vox2, axis=0)
    assert vo.shape == vu.shape and (vo == vu).all()


NUSC = ROOT / "data/nuscenes/samples/LIDAR_TOP"


@pytest.mark.skipif(not NUSC.exists(), reason="nuScenes not available")
@pytest.mark.parametrize("posq", [64.0, 4.0])
def test_roundtrip_crop_nuscenes(posq, run="EXP-0191"):
    """ADR-0016 (2026-12-11): the nuScenes stream (LATN: firing units, side-information times, mirrored scan) decodes
    every return to its voxel, in order (with a KITTI-trained model - the stream is valid whatever the model)."""
    from pcc.data import nuscenes
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.data_nuscenes import NuScenesLatticeFrames
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    f = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 500)[0]
    ds = NuScenesLatticeFrames([f])
    if len(ds) == 0:
        pytest.skip("no nuScenes sensor cache")
    b = collate([ds[0]])
    keep = (b["laser"] >= 20) & (b["laser"] < 26) & (b["u"] < 120)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    b["laser"] = b["laser"] - 20
    stream, st = codec.encode(model, kw, b, posq)
    assert stream[:4] == b"LATN"
    vox, _ = codec.decode(model, kw, stream)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()


@pytest.mark.parametrize("S", [4, 8])
def test_roundtrip_sectors(S, run="EXP-0191"):
    """HB-151 (2026-12-11): with the scan cut into S azimuth sectors decoded as independent chains (all advanced each
    step), every return decodes to its voxel, in order, and the wavefront needs far fewer steps."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    keep = b["laser"] < 3
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    posq = 16.0
    s1, st1 = codec.encode(model, kw, b, posq)
    kws = dict(kw, sectors=S)
    sS, stS = codec.encode(model, kws, b, posq)
    vox, _ = codec.decode(model, kws, sS)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    assert stS["steps"] < st1["steps"] / (S / 2)


@pytest.mark.parametrize("S", [0, 4])
def test_roundtrip_bands(S, run="EXP-0191"):
    """HB-164 (2026-12-14): with the lasers cut into bands (here 0-2 / 3-5) advanced in parallel - alone and with
    sectors - every return decodes to its voxel, in order, and the wavefront needs fewer steps than without bands."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    keep = b["laser"] < 6
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    posq = 16.0
    kw0 = dict(kw, sectors=S) if S else kw
    s1, st1 = codec.encode(model, kw0, b, posq, lead=6)
    kwb = dict(kw0, bands=(3,))
    sB, stB = codec.encode(model, kwb, b, posq, lead=6)
    vox, _ = codec.decode(model, kwb, sB, lead=6)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    assert stB["steps"] < st1["steps"]


def test_steps_cpp_identical():
    """2026-12-11: the C++ step coders (src/pcc/coding/csrc/lattice_ac.cpp) write the same bytes as the Python
    reference versions (LAT2, LAT3 on a whole KITTI scan; the nuScenes return mask) and decode them back."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate

    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    u_list = [b["u"].numpy()[ix].astype(np.int64) for ix in idx]
    counts = [len(ix) for ix in idx]
    th0 = np.array([b["th0"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    th0_q = codec.quant_side(th0, th0 * 0, th0 * 0)[0]
    a0 = codec.start_units(th0_q)
    f0 = codec.mask_offsets(th0_q.astype(np.float64) * codec.Q_TH0, codec.UNIT)   # a mask over 0.09-deg units
    cases = [(codec.code_steps_py, codec.code_steps, ()), (codec.code_steps_xl_py, codec.code_steps_xl, (a0,)),
             (codec.code_steps_mask_py, codec.code_steps_mask, (f0,))]
    lim = [u[u < 600] for u in u_list]                         # the mask coder in Python is slow: a crop of the scan
    for (py, cpp, extra), ul in zip(cases, (u_list, u_list, lim)):
        cn = [len(u) for u in ul]
        ep, ec = codec.Enc(), codec.Enc()
        py(ep, ul, cn, *extra)
        cpp(ec, ul, cn, *extra)
        bp, bc = ep.finish(), ec.finish()
        assert bp == bc
        assert abs(ep.bits["steps"] - ec.bits["steps"]) < 1e-6 * ep.bits["steps"]
        back = cpp(codec.Dec(bp), None, cn, *extra)
        assert all(np.array_equal(x, y) for x, y in zip(ul, back))


@pytest.mark.parametrize("posq", [16.0, 8.0])
def test_roundtrip_crop_tol(posq, run="EXP-0192"):
    """HB-122 (2026-12-11): with tol the encoder may send any voxel within tol of each point; the same decoder returns
    every point, in order, within tol of its original, and the stream is not longer."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, load_fb_base, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 300)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    s0, _ = codec.encode(model, kw, b, posq, fb)
    s1, st = codec.encode(model, kw, b, posq, fb, tol=0.02)
    vox, _ = codec.decode(model, kw, s1, fb)
    p = b["p"].numpy()
    assert vox.shape == p.shape
    err = np.linalg.norm((vox * posq - OFF_MM) / 1000.0 - p, axis=1)
    assert err.max() <= 0.02 + 1e-9
    assert len(s1) <= len(s0)
    assert st.get("tol_changed", 0) > 0


@pytest.mark.parametrize("run,nusc", [("EXP-0192", False), ("EXP-0161", False)])
def test_roundtrip_crop_ray(run, nusc):
    """HB-122 ray mode (2026-12-11, stream LATR): every decoded point within 2 cm of its original, in order; most are
    placed near their predicted ray (a depth cell and lateral steps); unreachable rays keep the raw voxel."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from train_lattice import load_config, load_fb_base, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 300)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    s, st = codec.encode(model, kw, b, 16.0, fb, ray_tau=0.02)
    assert s[:4] == b"LATR"
    pts, _ = codec.decode(model, kw, s, fb)
    p = b["p"].numpy()
    assert pts.shape == p.shape
    assert np.linalg.norm(pts - p, axis=1).max() <= 0.02 + 1e-9
    assert st["cells"] > 0.99 * len(p)


def test_roundtrip_nusc_ray(run="EXP-0191"):
    """HB-122 ray mode on nuScenes (LATR with the return masks; a KITTI model - the bits do not matter here): the decoder
    returns the scene points in the file's order and frame (firing offsets in the header), each within 2 cm."""
    from pcc.data import nuscenes
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.data_nuscenes import NuScenesLatticeFrames
    from train_lattice import load_config, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 20) if (ROOT / "data/nuscenes").exists() else []
    if not ck.exists() or not files:
        pytest.skip("no checkpoint or no nuScenes")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    b = collate([NuScenesLatticeFrames([files[3]])[0]])
    keep = b["laser"] < 6
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    s, _ = codec.encode(model, kw, b, 16.0, None, ray_tau=0.02)
    pts, sd = codec.decode(model, kw, s, None)
    # the decoder returns the file's order and frame: compare with the file's scene points of those rings, in order
    xyz, ring, _ = nuscenes.read_scan(files[3])
    ref = xyz[ring >= nuscenes.N_RINGS - 6]
    assert sd.get("file_order") and pts.shape == ref.shape
    assert np.linalg.norm(pts - ref, axis=1).max() <= 0.02 + 1e-9


@pytest.mark.parametrize("run", ["EXP-0173"])
def test_roundtrip_tiles_with_surprise(run):
    """2026-12-14: a model with the neighbour-surprise feature (its base model's bits of each decoded point) under
    sectors and laser bands - the base model is cut like the main model (with_tiling) on both sides - decodes every
    return to its voxel, in order."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, load_fb_base, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu")
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 600)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    posq = 16.0
    kwt = dict(kw, sectors=4, bands=(3,))
    stream, st = codec.encode(model, kwt, b, posq, fb, lead=6)
    vox, _ = codec.decode(model, kwt, stream, fb, lead=6)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()


def test_roundtrip_anchor_pointer(run="EXP-0213"):
    """HB-160 (2026-12-15): the pointer term over the anchors is zero at initialisation (the model equals the one
    without it) and, once non-zero, the codec - whose mixture uses the same anchor_raw on the step's query rows -
    still decodes every return to its voxel, in order."""
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, load_fb_base, make_model, with_feedback

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    sd = torch.load(ck, map_location="cpu")["model"]
    base, kw = make_model(cfg["model"])
    base.load_state_dict(sd)
    base.eval()
    model, kw2 = make_model(dict(cfg["model"], anchor_ptr=True))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("ptr_") for k in missing)
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 400)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    with torch.no_grad():
        ctx = with_feedback(build_context(b, 16.0, **kw), fb, b, 16.0, kw)
        assert torch.equal(base(ctx), model(ctx))
        torch.manual_seed(0)
        for m_ in (model.ptr_q, model.ptr_lin):
            m_.weight.normal_(0, 0.05)
            m_.bias.normal_(0, 0.05)
    stream, _ = codec.encode(model, kw2, b, 16.0, fb)
    vox, _ = codec.decode(model, kw2, stream, fb)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 16.0).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()


def test_roundtrip_geo_surprise():
    """2026-12-15: the neighbours' own prediction errors as the surprise feature (no base model): the codec stores each
    point's error once decoded and the model reads them for its neighbours - lossless, and the coder's ideal range bits
    match the training path's (full-frame) estimate on the crop."""
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    cfg = load_config(str(ROOT / "configs/lattice/EXP-0223_lattice_dev_geo_surprise.yaml"))
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    assert kw.get("geo_surprise")
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 400)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    stream, st = codec.encode(model, kw, b, 16.0, None)
    vox, _ = codec.decode(model, kw, stream, None)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 16.0).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    with torch.no_grad():
        model(build_context(b, 16.0, **kw))
    est = float(model.last_parts[0].sum())
    assert abs(st["est_bits"]["range"] / est - 1) < 1e-3


def test_roundtrip_inter(run="EXP-0220"):
    """2026-12-15 (HB-119): the inter lattice - the previous scan at the same posQ, placed once per frame with this
    frame's side information, and the relative pose as 6 float32 after the header - decodes every return to its voxel,
    in order, given the previous scan's voxels; without them it does not."""
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import frames_for, load_config, load_fb_base, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[401])
    b = collate([frames_for([f], kw)[0]])
    posq = 16.0
    pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    keep = (b["laser"] < 6) & (b["u"] < 300)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    stream, _ = codec.encode(model, kw, b, posq, fb)
    vox, _ = codec.decode(model, kw, stream, fb, prev_vox=pv)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()


@pytest.mark.parametrize("free,tau", [(False, 0.0), (True, 0.0), (True, 0.2)])
def test_roundtrip_inter_canon(free, tau, run="EXP-0256"):
    """HB-221 (2026-12-23): mode 2 (ray first) on the tiled inter model (F4's dev form): decodes every return to its
    voxel in order (plain) or the same voxel set (with the encoder's moves), given the previous scan's voxels."""
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import frames_for, load_config, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    kw = dict(kw, lat_edge=True, lat_canon=2, lat_canon_tau=tau)
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[401])
    b = collate([frames_for([f], kw)[0]])
    posq = 16.0
    pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    keep = (b["laser"] < 6) & (b["u"] < 300)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    stream, st = codec.encode(model, kw, b, posq, free=free)
    assert st.get("canon_miss", -1) == 0
    vox, _ = codec.decode(model, kw, stream, prev_vox=pv)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    if free:
        vu, vo = np.unique(vin, axis=0), np.unique(vox, axis=0)
        assert vo.shape == vu.shape and (vo == vu).all()
    else:
        assert vox.shape == vin.shape and (vox == vin).all()


@pytest.mark.parametrize("S", [0, 4])
def test_roundtrip_row_key_decoded(S):
    """HB-170 (2026-12-18): the rows-above windows placed among the row's decoded azimuths (row_key "decoded") -
    with and without sectors + bands - decode every return to its voxel, in order; the coder's ideal range bits match
    the training path's (full-frame) estimate, so the codec's wavefront and local arrays place the windows as training
    does; and the windows differ from the nominal ones on a frame whose nominal azimuths drift (08/002000)."""
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    cfg = load_config(str(ROOT / "configs/lattice/EXP-0238_lattice_dev_rowkey_decoded.yaml"))
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    assert kw.get("row_key") == "decoded"
    if S:
        kw = dict(kw, sectors=S, bands=(3,))
    f = str(ROOT / "data/semantickitti/sequences/08/velodyne/002000.bin")
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 1500)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    stream, st = codec.encode(model, kw, b, 16.0, None, lead=6)
    vox, _ = codec.decode(model, kw, stream, None, lead=6)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 16.0).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    with torch.no_grad():
        model(build_context(b, 16.0, **kw))
        est = float(model.last_parts[0].sum())
        model(build_context(b, 16.0, **dict(kw, row_key="nominal")))
        est_nom = float(model.last_parts[0].sum())
    assert abs(st["est_bits"]["range"] / est - 1) < 1e-3
    assert abs(est_nom / est - 1) > 1e-3


@pytest.mark.parametrize("S", [4, 8])
def test_roundtrip_head_offsets(S):
    """HB-175 (2026-12-18): the chain heads' azimuth offsets (sent after the steps, the heads aim at nominal + offset)
    with sectors + bands and decoded windows: every return decodes to its voxel, in order; the offsets are coded
    ("head" bits); and the coder's ideal range bits match the training path's estimate with the same offsets taken from
    the true points (the codec's heads and local arrays agree with build_context's fallback)."""
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    cfg = load_config(str(ROOT / "configs/lattice/EXP-0238_lattice_dev_rowkey_decoded.yaml"))
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    kw = dict(kw, sectors=S, bands=(3,), head_offsets=10.0)
    f = str(ROOT / "data/semantickitti/sequences/08/velodyne/002000.bin")
    b = collate([LatticeFrames([f])[0]])
    keep = b["laser"] < 6
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    stream, st = codec.encode(model, kw, b, 16.0, None, lead=6)
    vox, _ = codec.decode(model, kw, stream, None, lead=6)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 16.0).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    assert 6 * S <= st["heads"] <= 6 * (S + 1)                      # each chain's first return (+ a wrapped sector's)
    assert st["est_bits"].get("head", 0) > 0
    with torch.no_grad():
        model(build_context(b, 16.0, **kw))
        est = float(model.last_parts[0].sum())
    assert abs(st["est_bits"]["range"] / est - 1) < 2e-3


@pytest.mark.parametrize("posq,free", [(4.0, False), (64.0, True)])
def test_roundtrip_lat_edge(posq, free):
    """HB-176 (2026-12-18): the lateral escape from the model's edge classes (lat_edge; then a "beyond 7" flag and the
    magnitude, the sign from the edge) decodes every return to its voxel - with the encoder's choices too, whose
    costs follow the same mode - and keeps the range bits (only the lateral coding changes)."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    cfg = load_config(str(ROOT / "configs/lattice/EXP-0238_lattice_dev_rowkey_decoded.yaml"))
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    kw = dict(kw, sectors=4, bands=(3,))
    f = str(ROOT / "data/semantickitti/sequences/08/velodyne/002000.bin")
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 1500)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    s0, st0 = codec.encode(model, kw, b, posq, None, lead=6)
    ke = dict(kw, lat_edge=True)
    s1, st1 = codec.encode(model, ke, b, posq, None, free=free, lead=6)
    vox, _ = codec.decode(model, ke, s1, None, lead=6)
    vin = np.unique(np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64), axis=0)
    vout = np.unique(vox, axis=0)
    assert vout.shape == vin.shape and (vout == vin).all()
    if not free:
        assert abs(st1["est_bits"]["range"] - st0["est_bits"]["range"]) < 1e-6


def test_roundtrip_messages():
    """HB-181 (2026-12-19): messages on the acquisition graph in the real codec (each slot reads its neighbour's stored
    message; a decoded return's message from the message-free pass and its decoded ray voxel): every return decodes to
    its voxel, in order, and the coder's ideal range bits match the training path's estimate with the same messages
    (with_messages), which differs from the estimate without them."""
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import MSG_G
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model, with_messages

    cfg = load_config(str(ROOT / "configs/lattice/EXP-0249_lattice_dev_messages.yaml"))
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    F0 = 6
    with torch.no_grad():                         # messages that matter (the message inputs and the output heads
        W = model.mlp[0].weight                   # start at zero weight)
        for s_ in range(model.n_slots):
            W[:, s_ * (F0 + MSG_G) + F0:(s_ + 1) * (F0 + MSG_G)] = 2.0 * torch.randn(W.shape[0], MSG_G)
        model.head.weight.normal_(0.0, 0.1)
        model.anchor_head.weight.normal_(0.0, 0.1)
    kw = dict(kw, sectors=4, bands=(3,))
    f = str(ROOT / "data/semantickitti/sequences/08/velodyne/002000.bin")
    b = collate([LatticeFrames([f])[0]])
    keep = b["laser"] < 6
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    stream, st = codec.encode(model, kw, b, 16.0, None, lead=6)
    vox, _ = codec.decode(model, kw, stream, None, lead=6)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 16.0).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    with torch.no_grad():
        ctx = build_context(b, 16.0, **kw)
        model(with_messages(ctx, model))
        est = float(model.last_parts[0].sum())
        ctx0 = dict(ctx)
        ctx0["f_slot"] = torch.cat([ctx["f_slot"], torch.zeros(*ctx["f_slot"].shape[:2], MSG_G)], 2)
        model(ctx0)
        est0 = float(model.last_parts[0].sum())
    assert abs(st["est_bits"]["range"] / est - 1) < 2e-3, (st["est_bits"]["range"], est)
    assert abs(est0 / est - 1) > 2e-2, (est0, est)


def test_roundtrip_stagger():
    """HB-179 (2026-12-19): brick-laid tiles (each band's sectors moved by band x stagger; a covered target reads the band
    above's chain with its sector index, and the wavefront waits for it): every return decodes to its voxel, in order;
    the coder's ideal range bits match the training path's estimate with the same tiles (the codec's windows, waits and
    local arrays agree with build_context's cross-band rule), which differs from the unstaggered tiles. (The steps grow:
    a band's bottom laser lags its top by more than (lasers - 1) x lead, and the waits cascade - ANA-0024 4.12.)"""
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    cfg = load_config(str(ROOT / "configs/lattice/EXP-0238_lattice_dev_rowkey_decoded.yaml"))
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    kw0 = dict(kw, sectors=4, bands=(4, 8))
    kw = dict(kw0, stagger=6.0)                  # bands of 4, lead 6: >= 24 firings (4 deg) needed
    f = str(ROOT / "data/semantickitti/sequences/08/velodyne/002000.bin")
    b = collate([LatticeFrames([f])[0]])
    keep = b["laser"] < 12
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    stream, st = codec.encode(model, kw, b, 16.0, None, lead=6)
    vox, _ = codec.decode(model, kw, stream, None, lead=6)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 16.0).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    _, st0 = codec.encode(model, kw0, b, 16.0, None, lead=6)
    with torch.no_grad():
        model(build_context(b, 16.0, **kw))
        est = float(model.last_parts[0].sum())
        model(build_context(b, 16.0, **kw0))
        est0 = float(model.last_parts[0].sum())
    assert abs(st["est_bits"]["range"] / est - 1) < 2e-3
    assert abs(est0 / est - 1) > 1e-3
    assert st["steps"] >= st0["steps"]


@pytest.mark.parametrize("units,free", [({"mode": "round"}, False), ({"mode": "free", "delta": 0.3}, True),
                                        ({"mode": "free", "beta": 0.25}, False), ({"mode": "rel", "beta": 2.0}, True)])
def test_roundtrip_units(units, free):
    """HB-177 (2026-12-19): the encoder's units (rounded from the azimuths, or chosen by the step coder's costs within
    a slack) are coded as usual and the unchanged decoder reproduces every voxel - with the encoder's choices too."""
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    cfg = load_config(str(ROOT / "configs/lattice/EXP-0238_lattice_dev_rowkey_decoded.yaml"))
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    kw = dict(kw, sectors=4, bands=(3,), lat_edge=True)
    f = str(ROOT / "data/semantickitti/sequences/08/velodyne/002000.bin")
    b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 6) & (b["u"] < 1500)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    ku = dict(kw, units=units)
    s1, st1 = codec.encode(model, ku, b, 16.0, None, free=free, lead=6)
    assert st1["units_changed"] > 0
    vox, _ = codec.decode(model, ku, s1, None, lead=6)
    vin = np.unique(np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 16.0).astype(np.int64), axis=0)
    vout = np.unique(vox, axis=0)
    assert vout.shape == vin.shape and (vout == vin).all()


@pytest.mark.parametrize("posq", [64.0, 16.0])
def test_roundtrip_free_final_features(posq):
    """2026-12-18: the encoder's symbol choices (HB-144) with the final configurations' features together - 4 sectors +
    laser bands, the neighbours' surprise from geometry, the previous scan (as its voxel set, prev_dedup) and the
    rows-above windows by decoded azimuths (HB-170): the same decoder returns the voxel set, and the stream is not
    longer than without the choices."""
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import frames_for, load_config, make_model

    cfg = load_config(str(ROOT / "configs/lattice/EXP-0237_lattice_dev_fast_inter.yaml"))
    cfg["model"]["row_key"] = "decoded"
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    kw = dict(kw, sectors=4, bands=(3,))
    assert kw.get("geo_surprise") and kw.get("prev_dedup") and kw.get("temporal")
    f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[401])
    b = collate([frames_for([f], kw)[0]])
    pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    keep = (b["laser"] < 6) & (b["u"] < 600)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    s0, _ = codec.encode(model, kw, b, posq, None, lead=6)
    s1, st = codec.encode(model, kw, b, posq, None, free=True, lead=6)
    vox, _ = codec.decode(model, kw, s1, None, lead=6, prev_vox=pv)
    vin = np.unique(np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64), axis=0)
    vout = np.unique(vox, axis=0)
    assert vout.shape == vin.shape and (vout == vin).all()
    assert len(s1) <= len(s0)


@pytest.mark.skipif(not NUSC.exists(), reason="nuScenes not available")
@pytest.mark.parametrize("free", [False, True])
def test_roundtrip_nuscenes_canon(free, run="EXP-0243", posq=16.0):
    """HB-221 (2026-12-23): mode 2 (ray first) on the nuScenes stream (LATN, mirrored scan, the previous sweep) with
    the final nuScenes model: every return to its voxel in order (plain), the same voxel set (with moves)."""
    from pcc.data import nuscenes
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.data_nuscenes import NuScenesLatticeFrames
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, load_fb_base, make_model

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    kw = dict(kw, lat_edge=True, lat_canon=2)
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    f = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 500)[1]
    ds = NuScenesLatticeFrames([f], temporal=True)
    if len(ds) == 0:
        pytest.skip("no nuScenes sensor cache")
    b = collate([ds[0]])
    pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    keep = (b["laser"] >= 20) & (b["laser"] < 26) & (b["u"] < 160)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    b["laser"] = b["laser"] - 20
    stream, st = codec.encode(model, kw, b, posq, fb, free=free)
    assert stream[:4] == b"LATN" and st.get("canon_miss", -1) == 0
    vox, _ = codec.decode(model, kw, stream, fb, prev_vox=pv)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    if free:
        vu, vo = np.unique(vin, axis=0), np.unique(vox, axis=0)
        assert vo.shape == vu.shape and (vo == vu).all()
    else:
        assert vox.shape == vin.shape and (vox == vin).all()


@pytest.mark.skipif(not NUSC.exists(), reason="nuScenes not available")
@pytest.mark.parametrize("posq", [64.0, 8.0])
def test_roundtrip_nuscenes_inter(posq):
    """HB-154 (2026-12-18): the nuScenes stream (LATN) with the previous sweep - its points mirrored, the ego-pose
    transform conjugated by the mirror and sent as 6 float32, the placed points timed from their azimuth (the nuScenes
    time model) - decodes every return to its voxel given the previous sweep's voxels (prev_dedup)."""
    from pcc.data import nuscenes
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.data_nuscenes import NuScenesLatticeFrames
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    cfg = load_config(str(next((ROOT / "configs/lattice").glob("EXP-0205_*.yaml"))))
    cfg["model"].update(temporal=4, temporal_rows=[-1, 0, 1], prev_dedup=True, fb_base="geo")
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    f = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 500)[1]
    ds = NuScenesLatticeFrames([f], temporal=True)
    if len(ds) == 0:
        pytest.skip("no nuScenes sensor cache")
    b = collate([ds[0]])
    assert len(b["pp"]) > 1000
    pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    keep = (b["laser"] >= 20) & (b["laser"] < 26) & (b["u"] < 160)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    b["laser"] = b["laser"] - 20
    stream, st = codec.encode(model, kw, b, posq)
    assert stream[:4] == b"LATN"
    vox, _ = codec.decode(model, kw, stream, prev_vox=pv)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()


def test_steps_mask_prev_cpp_identical():
    """HB-208 (2026-12-21): the return mask with the previous sweep's masks as context (kind "maskt", stream LATM) -
    the C++ coder writes the same bytes as the Python reference and decodes them back, with and without a firing
    shift; without prev the C++ coder writes the same bytes as before (kind "mask")."""
    from pcc.data import nuscenes
    from pcc.lattice import codec
    from pcc.lattice.data_nuscenes import NuScenesLatticeFrames, previous_masks

    files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 500)
    f = next((x for x in files if nuscenes.prev_sweep(x)[0] is not None), None)
    if f is None or len(NuScenesLatticeFrames([f])) == 0:
        pytest.skip("no nuScenes data / sensor cache")
    d = {k: v.numpy() for k, v in NuScenesLatticeFrames([f])[0].items()}
    laser = d["laser"]
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    th0 = np.array([d["th0"][ix[0]] if len(ix) else 0.0 for ix in idx])
    unit = float(np.float32(d["unit"][0]))
    f0 = codec.mask_offsets(codec.quant_side(th0, th0 * 0, th0 * 0)[0].astype(np.float64) * codec.Q_TH0, unit)
    ul = [d["u"][ix].astype(np.int64) for ix in idx]
    ul = [u[u < 400] for u in ul]                               # the Python coder is slow: a crop of the scan
    cn = [len(u) for u in ul]
    pm = previous_masks(f)
    assert pm is not None and len(pm["u"]) == 32
    for prev in (pm, dict(pm, shift=1), dict(pm, shift=-2)):
        ep, ec = codec.Enc(), codec.Enc()
        codec.code_steps_mask_py(ep, ul, cn, f0, prev)
        codec.code_steps_mask(ec, ul, cn, f0, prev)
        bp, bc = ep.finish(), ec.finish()
        assert bp == bc
        assert abs(ep.bits["steps"] - ec.bits["steps"]) < 1e-6 * ep.bits["steps"]
        back = codec.code_steps_mask(codec.Dec(bp), None, cn, f0, prev)
        assert all(np.array_equal(x, y) for x, y in zip(ul, back))
    e0, e1 = codec.Enc(), codec.Enc()
    codec.code_steps_mask_py(e0, ul, cn, f0)
    codec.code_steps_mask(e1, ul, cn, f0)
    b0, b1 = e0.finish(), e1.finish()
    assert b0 == b1
    e2 = codec.Enc()
    codec.code_steps_mask(e2, ul, cn, f0, pm)
    assert e2.bits["steps"] < e1.bits["steps"]              # the previous sweep predicts the mask (this crop)


@pytest.mark.parametrize("posq", [16.0])
def test_roundtrip_nuscenes_inter_prev_masks(posq):
    """HB-208 (2026-12-21): the nuScenes inter stream with the previous sweep's masks (LATM) decodes every return to its
    voxel given the previous sweep's voxels and masks; decode returns this sweep's masks as encode does."""
    from pcc.data import nuscenes
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.data_nuscenes import NuScenesLatticeFrames, previous_masks
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    cfg = load_config(str(next((ROOT / "configs/lattice").glob("EXP-0205_*.yaml"))))
    cfg["model"].update(temporal=4, temporal_rows=[-1, 0, 1], prev_dedup=True, fb_base="geo")
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    f = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 500)[3]     # a crop where LATM is cheaper
    ds = NuScenesLatticeFrames([f], temporal=True)
    if len(ds) == 0:
        pytest.skip("no nuScenes sensor cache")
    b = collate([ds[0]])
    pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    pm = previous_masks(f)
    keep = (b["laser"] >= 20) & (b["laser"] < 26) & (b["u"] < 160)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    b["laser"] = b["laser"] - 20
    pm = dict(f0=pm["f0"][20:26], u=pm["u"][20:26])          # the same lasers of the previous sweep
    s0, _ = codec.encode(model, kw, b, posq)
    stream, st = codec.encode(model, kw, b, posq, prev_masks=pm)
    assert stream[:4] == b"LATM" and s0[:4] == b"LATN" and st["latm"]       # the encoder's choice (HB-208)
    vox, sd = codec.decode(model, kw, stream, prev_vox=pv, prev_masks=pm)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    assert all(np.array_equal(x, y) for x, y in zip(sd["masks"]["u"], st["masks"]["u"]))
    assert np.array_equal(sd["masks"]["f0"], st["masks"]["f0"])
    with pytest.raises(AssertionError):
        codec.decode(model, kw, stream, prev_vox=pv)
