"""HB-199 (2026-12-19): the laser-split hybrid's lattice part - the top lasers' returns sent in a stream that carries
every laser's side information (codec.encode(side_all=...): the lower lasers with n_k = 0), so that the octree part of
the hybrid reads the cones and the motion from the lattice header."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))

FRAME = ROOT / "data/semantickitti/sequences/08/velodyne/002000.bin"
pytestmark = pytest.mark.skipif(not FRAME.exists(), reason="SemanticKITTI not linked")


def _setup():
    from pcc.lattice.data import LatticeFrames, collate
    from train_lattice import load_config, make_model
    cfg = load_config(str(ROOT / "configs/lattice/EXP-0253_lattice_dev_h_off.yaml"))
    torch.manual_seed(0)
    model, kw = make_model(cfg["model"])
    model.eval()
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
    b = collate([LatticeFrames([str(FRAME)], h_off=0.026)[0]])
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    side_all = {k_: np.array([b[k_].numpy()[ix[0]] for ix in idx]) for k_ in ("th0", "a", "c")}
    return model, kw, b, side_all


def _top(b, L):
    keep = b["laser"] < L
    return {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}


@pytest.mark.parametrize("posq", [64.0, 16.0])
def test_hybrid_lattice_part_roundtrip(posq):
    """The top 6 lasers with all 64 lasers' side information: lossless, the decoder returns every laser's cones as the
    full frame's header has them, and the payload's model bits are those of the 6-laser stream (the lower lasers have
    no returns; the top lasers' context reads only the rows above)."""
    from pcc.lattice import codec
    from pcc.lattice.model import OFF_MM
    model, kw, b, side_all = _setup()
    kw = dict(kw, hdr_table="kitti_hdl64_h026")
    bt = _top(b, 6)
    stream, st = codec.encode(model, kw, bt, posq, None, side_all=side_all)
    vox, sd = codec.decode(model, kw, stream, None)
    vin = np.round((bt["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    side = sd["side"]
    assert side["K"] == 64 and list(side["n"][6:]) == [0] * 58
    # every laser's cones as the full frame's own header carries them (the same quantisation)
    ka, kc = codec.side_scales(side_all["a"], side_all["c"])
    th0_q, a_q, c_q = codec.quant_side(side_all["th0"], side_all["a"], side_all["c"], ka, kc)
    np.testing.assert_allclose(side["a"], a_q.astype(np.float64) * codec.Q_A * 2 ** ka)
    np.testing.assert_allclose(side["c"], c_q.astype(np.float64) * codec.Q_C * 2 ** kc)
    # the compact header (K = 64 matches the table) is used
    assert stream[4 + 2] & 0x80
    # the model bits: as the 6-laser stream's
    s6, st6 = codec.encode(model, dict(kw, hdr_table=None), bt, posq, None)
    for part in ("range", "lateral"):
        assert abs(st["est_bits"][part] - st6["est_bits"][part]) < 1e-6 * max(1.0, st6["est_bits"][part]), part
    assert abs(st["est_bits"]["steps"] - st6["est_bits"]["steps"]) < 1e-6 * max(1.0, st6["est_bits"]["steps"])


def test_hybrid_sector_subset_roundtrip():
    """HB-200: the lattice part is a per-sector subset (rows with gaps; some rows start after their first return). Each
    such row is re-based (u from 0, th0 moved by the same units) and the stream decodes to the subset's voxels with no
    extra side information (each laser's count and the gaps as steps)."""
    import math
    from pcc.lattice import codec
    from pcc.lattice.context import UNIT
    from pcc.lattice.model import OFF_MM
    model, kw, b, side_all = _setup()
    kw = dict(kw, hdr_table="kitti_hdl64_h026")
    posq = 64.0
    p = b["p"].numpy()
    laser = b["laser"].numpy()
    sec = np.clip(((np.arctan2(p[:, 1], p[:, 0]) + math.pi) / (2 * math.pi) * 16).astype(np.int64), 0, 15)
    Ls = np.array([6, 6, 3, 3, 0, 0, 6, 6, 4, 4, 6, 6, 2, 2, 6, 6])     # gaps in lasers 0..5; rows start mid-scan
    keep = torch.from_numpy(laser < Ls[sec])
    bt = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    lt, ut = bt["laser"].numpy(), bt["u"].numpy().copy()
    th0n = np.asarray(side_all["th0"], dtype=np.float64).copy()
    moved = 0
    for k in range(64):
        ik = np.where(lt == k)[0]
        if len(ik) and ut[ik[0]] != 0:
            th0n[k] = float(np.angle(np.exp(1j * (th0n[k] + ut[ik[0]] * UNIT))))
            ut[ik] -= ut[ik[0]]
            moved += 1
    assert moved > 0, "the test needs rows that start after their first return"
    bt = dict(bt, u=torch.from_numpy(ut).to(bt["u"].dtype))
    stream, st = codec.encode(model, kw, bt, posq, None, side_all=dict(side_all, th0=th0n))
    vox, sd = codec.decode(model, kw, stream, None)
    vin = np.round((bt["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    assert sd["side"]["K"] == 64 and list(sd["side"]["n"][6:]) == [0] * 58
