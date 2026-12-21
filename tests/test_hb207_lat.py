"""HB-207 inter (2026-12-21, GPU): UCMCone's lattice pathway (lat=True: the lattice part through its own MLP next to the
previous scan's pathway) starts as an identity - its last layer is zero-initialised, so with any trained weights that
lack it, the octree part's bits are those of the model without it; with a nonzero last layer they change, and the
lattice part enters only through sensor["lat"]. Skipped without CUDA (TorchSparse needs it at import)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))

W = ROOT / "outputs/runs/EXP-0203/model_final.pt"          # the inter octree (prev both), no lattice pathway


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TorchSparse needs CUDA")
def test_lat_pathway_identity_at_init():
    if not W.exists():
        pytest.skip("no EXP-0203 weights")
    from finetune import sensor_any, voxels
    from pcc.anypcc.model import UCMCone
    from pcc.lattice.sensor import read_lattice
    from torchsparse import SparseTensor

    f = str(ROOT / "data/semantickitti/sequences/08/velodyne/000400.bin")
    xyz, laser = read_lattice(f)
    keep = laser < 40                                    # the lattice part: the top 40 lasers
    q = 64.0
    C = voxels(xyz[~keep], q)
    sd = torch.load(W, map_location="cpu")
    bits = {}
    for lat in (False, True, "perturbed"):
        m = UCMCone(64, 5, device="cuda", cone=True, max_node_mm=512.0, prev="both", lat=bool(lat))
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected
        assert all(k.startswith("lat_mlp.") for k in missing) and (bool(lat) == bool(missing))
        if lat == "perturbed":
            with torch.no_grad():
                last = [p for n_, p in m.lat_mlp.named_parameters() if n_.endswith("weight")][-1]
                last.normal_(0.0, 0.05)
        m.eval()
        s = dict(sensor_any(f, 0.0, with_prev=True))
        s["prev_q"] = q
        if lat:
            s["lat"] = xyz[keep]
        x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
        with torch.no_grad():
            bits[lat] = float(m(x, sensor=s, posq=q, return_bits=True))
    assert np.isfinite(list(bits.values())).all()
    assert abs(bits[True] - bits[False]) < 1e-4 * bits[False]
    assert abs(bits["perturbed"] - bits[False]) > 1e-4 * bits[False]
