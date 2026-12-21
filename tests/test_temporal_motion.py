"""HB-210 (2026-12-21): the scans' relative motion as global features of the inter lattice (model.temporal_motion) - the
model starts exactly as the same configuration without them (zero weights for the new inputs, same seed), the features
are finite, and they follow the relative pose (zero motion: the parallax floor)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))

F = str(ROOT / "data/semantickitti/sequences/08/velodyne/000400.bin")


def _models():
    from train_lattice import load_config, make_model
    cfg = load_config(str(ROOT / "configs/lattice/EXP-0265_lattice_dev_inter_msg_hoff.yaml"))["model"]
    torch.manual_seed(0)
    m0, kw0 = make_model(dict(cfg))
    torch.manual_seed(0)
    m1, kw1 = make_model(dict(cfg, temporal_motion=True))
    return m0.eval(), kw0, m1.eval(), kw1


def test_identity_at_init_and_features():
    from pcc.lattice.context import build_context
    from pcc.lattice.data import collate
    from train_lattice import N_MOTION, frames_for, with_messages

    m0, kw0, m1, kw1 = _models()
    assert kw1.get("temporal_motion") and not kw0.get("temporal_motion")
    assert m1.mlp[0].in_features == m0.mlp[0].in_features + N_MOTION
    b = collate([frames_for([F], kw0)[0]])
    keep = b["laser"] < 12                                   # a crop: the top 12 lasers (the previous scan kept whole)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    with torch.no_grad():
        c0 = build_context(b, 16.0, **kw0)
        c1 = build_context(b, 16.0, **kw1)
        assert c1["f_glob"].shape[1] == c0["f_glob"].shape[1] + N_MOTION
        assert torch.isfinite(c1["f_glob"]).all()
        assert torch.equal(c1["f_glob"][:, :-N_MOTION], c0["f_glob"])
        y0 = m0(with_messages(c0, m0))
        y1 = m1(with_messages(c1, m1))
    assert torch.allclose(y0, y1, atol=1e-5), float((y0 - y1).abs().max())
    # no motion: the parallax at its floor, the displacement at its floor
    b2 = dict(b)
    b2["T"] = torch.eye(4, dtype=b["T"].dtype)[None].expand_as(b["T"]).clone()
    with torch.no_grad():
        g = build_context(b2, 16.0, **kw1)["f_glob"][:, -N_MOTION:]
    assert np.allclose(g[:, 0].numpy(), np.log(1e-4) / 4.0, atol=1e-5)
    assert np.allclose(g[:, 2].numpy(), np.log(1e-3) / 4.0, atol=1e-5)
    # with the true motion the parallax varies with the predicted range
    assert float(c1["f_glob"][:, -N_MOTION].std()) > 0.05
