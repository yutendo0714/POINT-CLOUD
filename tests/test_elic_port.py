"""The ELiC port (src/pcc/models/elic) must reproduce the upstream model's estimated rate exactly."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "third_party" / "ELiCv1"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("dataset,sample,prequant", [
    ("SemanticKITTI", "SemanticKITTIExample/sample_0001.ply", False),
    ("Ford", "FordExample/sample_0001.ply", True),
])
@pytest.mark.parametrize("posq", [4, 16, 64])
def test_port_matches_upstream(dataset, sample, prequant, posq):
    sys.path.insert(0, str(UP))
    import model as up_model  # upstream third_party/ELiCv1/model.py
    from torchsparse import SparseTensor

    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.elic import ELiC, load_official_checkpoint

    ckpt = UP / "model" / dataset / "ELiCv1_K5.pt"
    up = up_model.ELiCv1(channels=32, kernel_size=3, K=5).cuda().eval()
    up.load_state_dict(torch.load(ckpt))
    ours = ELiC(32, 3, 5).cuda().eval()
    load_official_checkpoint(ours, str(ckpt))

    bxyz = frame_bxyz(str(UP / "data" / sample), posq, prequant, "cuda")
    with torch.no_grad():
        bpp_up = up(SparseTensor(coords=bxyz, feats=torch.ones((bxyz.shape[0], 1), device="cuda"))).item()
        out = ours(bxyz, posq=posq, return_details=True)
    bpp_ours = out["bpp"].item()
    assert abs(bpp_up - bpp_ours) <= 1e-5 * bpp_up, (bpp_up, bpp_ours)
    # per-level bits add up to the total
    lv_sum = sum(float(lv["bits_s0"].sum() + lv["bits_s1"].sum()) for lv in out["levels"])
    assert abs(lv_sum - out["bits"].item()) <= 1e-4 * lv_sum
