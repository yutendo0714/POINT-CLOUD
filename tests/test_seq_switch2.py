"""seq_switch_test2.header_side (2026-12-21, ANA-0026): the side state and the pose read from a lattice stream's header
equal what codec.decode returns (raw header: 8 lasers; compact header: all 64 lasers, an azimuth crop)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts/lattice", "scripts/analysis"):
    sys.path.insert(0, str(ROOT / p))
SCAN = ROOT / "data/semantickitti/sequences/08/velodyne/000101.bin"


@pytest.mark.parametrize("crop", ["lasers8", "azimuth"])
def test_header_side_matches_decode(crop):
    from hybrid_codec import subset
    from pcc.lattice import codec
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from seq_switch_test2 import header_side, lattice_model, norm_side

    run = "EXP-0256"
    if not (ROOT / "outputs/runs" / run / "ckpt_final.pt").exists():
        pytest.skip("no checkpoint")
    model, kw, fb = lattice_model(run, '{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}')
    b = collate([LatticeFrames([str(SCAN)], temporal=True, h_off=float(kw.get("h_off", 0.0)))[0]])
    keep = (b["laser"] < 8) & (b["u"] < 1400) if crop == "lasers8" else (b["u"] < 120)
    b = subset(b, keep)
    posq = 32.0
    pv = np.unique(np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64), axis=0)
    stream, _ = codec.encode(model, kw, b, posq, fb, lead=6, device="cpu")
    assert (stream[6] & 0x80) == (0x80 if crop == "azimuth" else 0)        # compact header only with 64 lasers
    side_h, Tq = header_side(stream, kw)
    _, sd = codec.decode(model, kw, stream, fb, lead=6, device="cpu", prev_vox=pv)
    for k in ("a", "c", "m"):
        assert np.array_equal(np.asarray(side_h[k]), np.asarray(sd["side"][k]), equal_nan=True), k
    assert side_h["K"] == sd["side"]["K"] and np.array_equal(side_h["n"], sd["side"]["n"])
    assert Tq is not None and np.allclose(Tq, sd["T"])
    ns = norm_side(sd["side"])
    assert len(ns["a"]) == 64 and ns["valid"] == (crop == "azimuth" and bool((np.asarray(sd["side"]["n"]) > 0).all()))
