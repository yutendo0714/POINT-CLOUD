"""HB-221 (2026-12-23): the training targets of split: ray - a return whose voxel the predicted ray crosses is carried
by that voxel's own segment with lateral 0 (the codec's lat_canon 2 names); the others keep split: center's targets."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))


@pytest.mark.parametrize("posq", [64.0, 4.0])
def test_split_ray_targets(posq, run="EXP-0255"):
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, make_model

    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    _, kw = make_model(cfg["model"])
    f = ROOT / "data/semantickitti/sequences/08/velodyne/000400.bin"
    if not f.exists():
        pytest.skip("no KITTI data")
    b = collate([LatticeFrames([str(f)], h_off=float(kw.get("h_off", 0.0)))[0]])
    keep = (b["laser"] < 8) & (b["u"] < 400)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    with torch.no_grad():
        cc = build_context(b, posq, **dict(kw, split="center"), return_internal=True)
        cr = build_context(b, posq, **dict(kw, split="ray"), return_internal=True)
    dc = cc["lat_cls"] - 7
    dr = cr["lat_cls"] - 7
    o, d = cr["int"]["o_f"].double(), cr["int"]["d_f"].double()
    vt = torch.round((b["p"].double() * 1000.0 + OFF_MM) / posq)
    onr = codec.on_ray(vt[:, None], o, d, posq)[:, 0]
    changed = (dc != dr).any(1)
    # ray: every voxel the ray crosses has lateral 0; the others keep the centre's targets
    assert (dr[onr] == 0).all()
    assert torch.equal(dr[~onr], dc[~onr])
    assert torch.equal(cr["lo"][~onr], cc["lo"][~onr]) and torch.equal(cr["hi"][~onr], cc["hi"][~onr])
    # some on-ray voxels had a non-zero centre name (the case HB-221 mode 2 renames), not most of them
    assert 0 < int(changed.sum()) < 0.5 * len(dc)
    assert not changed[~onr].any()
