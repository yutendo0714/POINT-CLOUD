"""The TorchSparse port of SparsePCGC's offset network reproduces the official MinkowskiEngine model.

Reference: outputs/tests/offset_ref_q16.npz, written in the .venv-me environment by
  .venv-me/bin/python scripts/analysis/offset_port_reference.py \
      --ply outputs/runs/EXP-0054/KITTI_q1mm/posQ16/codec/11_000000.ply --posq 16 --out outputs/tests/offset_ref_q16.npz
(an ELiC-decoded KITTI frame on the posQ=16 grid; official weights).
"""
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "outputs" / "tests" / "offset_ref_q16.npz"
CKPT = Path("/dpl/sparsepcgc/ckpts/sparse_offset/epoch_last.pth")
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
              pytest.mark.skipif(not (REF.exists() and CKPT.exists()), reason="reference / checkpoint missing")]


@pytest.mark.parametrize("tf32", [False, True])
def test_offset_port_matches_minkowski(tf32):
    """TF32 off: exact up to fp32 summation order (the reference is ME on the CPU in fp32).
    TF32 on (TorchSparse's default on sm >= 80, used in training): ~1e-3 relative deviations."""
    import torchsparse.backends as tsb

    from pcc.models.offset import OffsetNet, load_official_offset

    ref = np.load(REF)
    model = OffsetNet().cuda().eval()
    load_official_offset(model, str(CKPT))
    q = torch.from_numpy(ref["q"]).cuda()
    bxyz = torch.cat([torch.zeros_like(q[:, :1]), q], dim=1).int()
    saved = tsb.allow_tf32
    tsb.allow_tf32 = tf32
    try:
        with torch.no_grad():
            off = model(bxyz).cpu().numpy()
    finally:
        tsb.allow_tf32 = saved
    want = ref["offset"]
    err = np.abs(off - want)
    tol = (1e-2, 1e-3) if tf32 else (1e-4, 1e-6)
    assert err.max() < tol[0] and err.mean() < tol[1], (err.max(), err.mean())


def test_context_hook_is_identity_at_init():
    from pcc.models.context import make_ctx_builder
    from pcc.models.elic.model import LevelInfo
    from pcc.models.offset import OffsetNet, load_official_offset

    ref = np.load(REF)
    q = torch.from_numpy(ref["q"][:20000]).cuda()
    bxyz = torch.cat([torch.zeros_like(q[:, :1]), q], dim=1).int()
    base = OffsetNet().cuda().eval()
    load_official_offset(base, str(CKPT))
    ctx = make_ctx_builder(dict(name="gfa3d", select="dist_all", degree="uniform", k_mean=12))
    ours = OffsetNet(ctx_builder=lambda c: ctx(c)[0], ctx_where=("first", "resnet")).cuda().eval()
    load_official_offset(ours, str(CKPT))
    level = LevelInfo(coords=q, bitdepth=14, total_bitdepth=14, posq=float(ref["posq"]))
    with torch.no_grad():
        a, b = base(bxyz), ours(bxyz, level)
    assert torch.equal(a, b)
