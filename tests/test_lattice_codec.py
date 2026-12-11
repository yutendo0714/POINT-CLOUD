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
