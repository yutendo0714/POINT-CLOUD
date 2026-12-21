"""HB-213 (2026-12-22): with temporal_fallback the base prediction of a return without its laser's history (a chain
start) comes from the previous scan's nearest placed point on its laser; every other return is unchanged, and the codec
decodes a tiled inter crop with it."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))

F = str(ROOT / "data/semantickitti/sequences/08/velodyne/000400.bin")


def _kw():
    from train_lattice import load_config, make_model
    cfg = load_config(str(ROOT / "configs/lattice/EXP-0256_lattice_dev_fast_inter_msg_hoff.yaml"))["model"]
    torch.manual_seed(0)
    m0, kw0 = make_model(dict(cfg))
    torch.manual_seed(0)
    m1, kw1 = make_model(dict(cfg, temporal_fallback=True))
    return m0.eval(), kw0, m1.eval(), kw1


def test_only_chain_starts_change():
    from pcc.lattice.context import build_context
    from pcc.lattice.data import collate
    from train_lattice import frames_for

    m0, kw0, m1, kw1 = _kw()
    assert kw1.get("temporal_fallback") and kw1.get("sectors")
    b = collate([frames_for([F], kw0)[0]])
    keep = b["laser"] < 16
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    with torch.no_grad():
        c0 = build_context(b, 4.0, **kw0)
        c1 = build_context(b, 4.0, **kw1)
    kinds = np.array(c0["slot_kind"])
    no_hist = ~c0["ok"].numpy()[:, kinds == 0].any(1)
    diff = ~np.isclose(c0["lrhat"].numpy(), c1["lrhat"].numpy())
    assert no_hist.sum() > 10 and diff.sum() > 0
    assert not (diff & ~no_hist).any()                       # only returns without their laser's history change
    # where it changed, the new base prediction is nearer the true range more often than not
    p = b["p"].numpy()
    r = np.linalg.norm(p, axis=1)
    e0 = np.abs(np.exp(c0["lrhat"].numpy()) - r)[diff]
    e1 = np.abs(np.exp(c1["lrhat"].numpy()) - r)[diff]
    assert np.mean(e1 < e0) > 0.5


def test_codec_roundtrip_with_fallback():
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import frames_for

    m0, kw0, m1, kw1 = _kw()
    b = collate([frames_for([F], kw1)[0]])
    posq = 16.0
    pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    keep = (b["laser"] < 6) & (b["u"] < 600)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    s1, _ = codec.encode(m1, kw1, b, posq, lead=6)
    vox, _ = codec.decode(m1, kw1, s1, prev_vox=pv, lead=6)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    s0, _ = codec.encode(m0, kw0, b, posq, lead=6)
    assert s0 != s1
