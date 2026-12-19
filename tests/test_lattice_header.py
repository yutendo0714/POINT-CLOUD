"""HB-194 (2026-12-19): the compact header (the per-laser side information against the sensor's constants)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))


def test_exp_golomb_roundtrip():
    from pcc.lattice.codec import BitR, BitW, eg_len
    rng = np.random.default_rng(0)
    vals = [int(v) for v in rng.integers(-70000, 70000, 300)] + list(range(-40, 41))
    for k in (0, 1, 3, 7):
        w = BitW()
        w.put(5, 3)
        for v in vals:
            w.eg(v, k)
        w.put(1, 1)
        assert w.n == 3 + sum(eg_len(v, k) for v in vals) + 1
        r = BitR(b"\x00" + w.bytes(), 1)
        assert r.get(3) == 5
        assert [r.eg(k) for _ in vals] == vals
        assert r.bit() == 1


def _kitti(h_off: float, u_max: int = 40):
    from pcc.lattice.data import LatticeFrames, collate
    f = str(ROOT / "data/semantickitti/sequences/08/velodyne/002000.bin")
    b = collate([LatticeFrames([f], h_off=h_off)[0]])
    keep = b["u"] < u_max                      # all 64 lasers (the compact header needs the table's K), few returns
    return {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}


def _model(run: str, **extra):
    from train_lattice import load_config, make_model
    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    cfg["model"].update(extra)
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    return model, kw


@pytest.mark.parametrize("h_off,table", [(0.0, "kitti_hdl64_h0"), (0.026, "kitti_hdl64_h026")])
def test_kitti_compact_header_roundtrip(h_off, table):
    """Lossless with the compact header; the header is smaller; the payload (the coded symbols) is the same bytes."""
    from pcc.lattice import codec
    from pcc.lattice.model import OFF_MM
    model, kw = _model("EXP-0238", **({"h_off": h_off} if h_off else {}))
    b = _kitti(h_off)
    assert int(b["laser"].max()) + 1 == 64
    s0, st0 = codec.encode(model, kw, b, 16.0)
    s1, st1 = codec.encode(model, dict(kw, hdr_table=table), b, 16.0)
    assert st1["header_bytes"] < st0["header_bytes"] - 150, (st0["header_bytes"], st1["header_bytes"])
    assert st1["payload_bytes"] == st0["payload_bytes"] and s1.endswith(s0[-st0["payload_bytes"]:])
    vox, _ = codec.decode(model, kw, s1)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 16.0).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()


def test_kitti_compact_header_scaled_cones():
    """A frame whose cone codes are scaled (side_scales > 0, highway frames): the fields fall back to raw where shorter;
    still lossless."""
    from pcc.lattice import codec
    from pcc.lattice.model import OFF_MM
    model, kw = _model("EXP-0238")
    b = _kitti(0.0)
    sel = b["laser"] == 60
    b["c"] = torch.where(sel, b["c"] * 0 + 1.2, b["c"])           # |c| = 1.2 m > the int16 range at 1e-5 m
    s1, st1 = codec.encode(model, dict(kw, hdr_table="kitti_hdl64_h0"), b, 64.0)
    vox, _ = codec.decode(model, kw, s1)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 64.0).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()


def test_kitti_compact_header_other_K_falls_back():
    """K differs from the table's (here 6 lasers): the raw header, as before."""
    from pcc.lattice import codec
    from pcc.lattice.model import OFF_MM
    model, kw = _model("EXP-0238")
    b = _kitti(0.0, u_max=200)
    keep = b["laser"] < 6
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    s0, st0 = codec.encode(model, kw, b, 16.0)
    s1, st1 = codec.encode(model, dict(kw, hdr_table="kitti_hdl64_h0"), b, 16.0)
    assert s0 == s1
    vox, _ = codec.decode(model, kw, s1)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 16.0).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()


@pytest.mark.skipif(not (ROOT / "data/nuscenes/samples/LIDAR_TOP").exists(), reason="nuScenes not available")
def test_nuscenes_compact_header_roundtrip():
    from pcc.data import nuscenes
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.data_nuscenes import NuScenesLatticeFrames
    from pcc.lattice.model import OFF_MM
    model, kw = _model("EXP-0230")
    f = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 500)[0]
    ds = NuScenesLatticeFrames([f])
    if len(ds) == 0:
        pytest.skip("no nuScenes sensor cache")
    b = collate([ds[0]])
    keep = b["u"] < 30
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    assert int(b["laser"].max()) + 1 == 32
    s0, st0 = codec.encode(model, kw, b, 16.0)
    s1, st1 = codec.encode(model, dict(kw, hdr_table="nusc_hdl32"), b, 16.0)
    assert s1[:4] == b"LATN" and st1["header_bytes"] < st0["header_bytes"] - 80, (st0["header_bytes"], st1["header_bytes"])
    vox, _ = codec.decode(model, kw, s1)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / 16.0).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
