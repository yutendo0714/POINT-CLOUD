"""The RENO port (src/pcc/models/reno) must reproduce upstream RENO's estimated rate exactly.

Upstream RENO builds its hierarchy with strided TorchSparse convolutions (FOG), which require the kernel-map
mode its own scripts set (kmap_mode = "hashmap"; the library default "hashmap_on_the_fly" mis-handles the
repeated downsampling). Upstream also needs duplicate-free coordinates. Our port uses ELiC's Morton hierarchy
(no strided convolutions), so it is independent of the mode.
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "third_party" / "RENO"
SAMPLE = ROOT / "third_party" / "ELiCv1" / "data" / "SemanticKITTIExample" / "sample_0001.ply"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _crop(bxyz, posq, radius_m):
    o = 131072 / posq
    d = (bxyz[:, 1:3].float() - o) * posq / 1000.0
    return bxyz[d.norm(dim=1) < radius_m]


@pytest.mark.parametrize("posq", [4, 16, 64])
def test_reno_port_matches_upstream(posq):
    sys.path.insert(0, str(UP))
    import network as up_network  # upstream third_party/RENO/network.py
    from torchsparse import SparseTensor
    from torchsparse.nn import functional as F

    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.reno import RENO, load_official_reno

    cfg = F.conv_config.get_default_conv_config()
    cfg.kmap_mode = "hashmap"  # as in upstream compress.py / train.py
    F.conv_config.set_global_conv_config(cfg)
    try:
        ckpt = UP / "model" / "SemanticKITTI" / "ckpt.pt"
        up = up_network.Network(channels=32, kernel_size=3).cuda().eval()
        up.load_state_dict(torch.load(ckpt))
        ours = RENO(32, 3).cuda().eval()
        load_official_reno(ours, str(ckpt))
        bxyz = torch.unique(_crop(frame_bxyz(str(SAMPLE), posq, False, "cuda"), posq, 8.0), dim=0)
        with torch.no_grad():
            bpp_up = up(SparseTensor(coords=bxyz, feats=torch.ones((bxyz.shape[0], 1), device="cuda"))).item()
            bpp_ours = ours(bxyz, posq=posq)["bpp"].item()
        assert abs(bpp_up - bpp_ours) <= 1e-5 * bpp_up, (bpp_up, bpp_ours)  # 2026-11-20: rel. diff <= 1e-7
    finally:
        F.conv_config.set_global_conv_config(F.conv_config.get_default_conv_config())
