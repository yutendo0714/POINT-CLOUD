"""HB-211 (2026-12-21): the previous scan's fit at the decoded neighbours (L1 and U) as global features of the inter
lattice (model.temporal_consistency) - the model starts exactly as the same configuration without them, the features
are finite and mostly valid, they track the true residuals (a frame against itself as its previous scan: near zero),
and the codec path decodes every return with the features in use."""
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
    m1, kw1 = make_model(dict(cfg, temporal_consistency=True))
    return m0.eval(), kw0, m1.eval(), kw1


def _crop(b, nl=12, umax=None):
    keep = b["laser"] < nl
    if umax is not None:
        keep = keep & (b["u"] < umax)
    return {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}


def test_identity_at_init_and_features():
    from pcc.lattice.context import build_context
    from pcc.lattice.data import collate
    from train_lattice import N_TC, frames_for, with_messages

    m0, kw0, m1, kw1 = _models()
    assert m1.mlp[0].in_features == m0.mlp[0].in_features + N_TC
    b = _crop(collate([frames_for([F], kw0)[0]]))
    with torch.no_grad():
        c0 = build_context(b, 16.0, **kw0)
        c1 = build_context(b, 16.0, **kw1)
        g = c1["f_glob"][:, -N_TC:]
        assert torch.isfinite(c1["f_glob"]).all()
        assert torch.equal(c1["f_glob"][:, :-N_TC], c0["f_glob"])
        assert float(g[:, 1].mean()) > 0.5 and float(g[:, 3].mean()) > 0.3      # L1 / U mostly valid
        assert torch.allclose(m0(with_messages(c0, m0)), m1(with_messages(c1, m1)), atol=1e-5)
        # the frame as its own previous scan (identity pose): the neighbours' residuals are tiny (voxel rounding)
        b2 = dict(b)
        b2["pp"] = b["p"].clone()
        b2["fid_pp"] = torch.zeros(len(b["p"]), dtype=torch.int64)
        b2["T"] = torch.eye(4, dtype=b["T"].dtype)[None].clone()
        g2 = build_context(b2, 4.0, **kw1)["f_glob"][:, -N_TC:]
    v = g2[:, 1] > 0
    assert float(((g2[v, 0] - 2.0) * 2.0).median()) < -2.5          # median residual < 10^-2.5
    assert float(((g[g[:, 1] > 0, 0] - 2.0) * 2.0).median()) > float(((g2[v, 0] - 2.0) * 2.0).median())


def test_codec_roundtrip_with_consistency():
    from pcc.lattice import codec
    from pcc.lattice.data import collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import N_TC, frames_for

    m0, kw0, m1, kw1 = _models()
    with torch.no_grad():
        lin = m1.mlp[0]
        pos = lin.in_features - m1.emb.embedding_dim - N_TC
        g = torch.Generator().manual_seed(2)
        lin.weight[:, pos:pos + N_TC] = torch.randn(lin.out_features, N_TC, generator=g) * 0.5
    b = collate([frames_for([F], kw1)[0]])
    posq = 16.0
    pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    b = _crop(b, 5, 250)
    s1, _ = codec.encode(m1, kw1, b, posq)
    vox, _ = codec.decode(m1, kw1, s1, prev_vox=pv)
    vin = np.round((b["p"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    s0, _ = codec.encode(m0, kw0, b, posq)
    assert s0 != s1
