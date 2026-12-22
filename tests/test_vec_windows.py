"""Decode speed (2026-12-22): the vectorised rows-above window placement (codec.VEC_WINDOWS) gives the same window
indices as the loop over rows and sector chains, so the streams are byte-identical; bsearch_rows is np.searchsorted
row by row (ties, NaN and infinite keys)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))

F = str(ROOT / "data/semantickitti/sequences/08/velodyne/000400.bin")


def test_bsearch_rows_is_searchsorted():
    from pcc.lattice.codec import bsearch_rows

    rng = np.random.default_rng(0)
    R, W = 40, 57
    A = np.full((R, W), np.inf)
    nv = rng.integers(0, W + 1, R)
    for r in range(R):
        v = np.sort(np.round(rng.normal(size=nv[r]), 1))           # many ties
        A[r, :nv[r]] = v
    rows = rng.integers(0, R, 5000)
    x = np.round(rng.normal(size=5000) * 1.2, 1)
    x[::97] = np.nan
    x[1::89] = np.inf
    x[2::83] = -np.inf
    got = bsearch_rows(A, rows, x, nv)
    want = np.array([np.searchsorted(A[r, :nv[r]], xi) for r, xi in zip(rows, x)])
    assert np.array_equal(got, want)


def _model(run):
    from train_lattice import load_config, load_fb_base, make_model
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip(f"{run} checkpoint missing")
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    return model.eval(), kw, fb


# the three placements: decoded azimuths with sector chains (0258 / 0260, tiled), decoded azimuths without sectors
# (0257 / 0259, untiled), nominal azimuths (0206)
@pytest.mark.parametrize("run,posq", [("EXP-0258", 16.0), ("EXP-0260", 64.0), ("EXP-0257", 4.0), ("EXP-0259", 32.0),
                                      ("EXP-0206", 8.0)])
def test_streams_identical(run, posq):
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import frames_for

    model, kw, fb = _model(run)
    b = collate([frames_for([F], kw)[0]])
    pv = None
    if kw.get("temporal"):
        pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    keep = (b["laser"] < 20) & (b["u"] < 900)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    old = codec.VEC_WINDOWS
    try:
        codec.VEC_WINDOWS = "0"
        s0, _ = codec.encode(model, kw, b, posq, fb, lead=6)
        codec.VEC_WINDOWS = "check"                                # asserts the same index on every call
        s1, _ = codec.encode(model, kw, b, posq, fb, lead=6)
        vox, _ = codec.decode(model, kw, s1, fb, prev_vox=pv, lead=6)
        codec.VEC_WINDOWS = "1"
        s2, _ = codec.encode(model, kw, b, posq, fb, lead=6)
    finally:
        codec.VEC_WINDOWS = old
    assert s0 == s1 == s2
    vin = np.unique(np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64), axis=0)
    assert np.array_equal(np.unique(vox, axis=0), vin)
