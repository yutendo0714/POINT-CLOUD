"""RENO port sanity with the official checkpoint.

A direct comparison with upstream network.py is not possible here: upstream builds its hierarchy with
FOG (stride-2 TorchSparse convolutions), which under the TorchSparse build of this environment drops
parents from the second downsampling on (checked 2026-11-20). The port uses ELiC's Morton hierarchy
(same coordinate/code sets, conventions checked line by line). With official weights, a faithful port
must give rates close to ELiC's (RENO is reported slightly worse) and far below an untrained model.
"""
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
def test_reno_official_weights_plausible(posq):
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.elic import ELiC, load_official_checkpoint
    from pcc.models.reno import RENO, load_official_reno

    reno = RENO(32, 3).cuda().eval()
    load_official_reno(reno, str(UP / "model" / "SemanticKITTI" / "ckpt.pt"))
    elic = ELiC(32, 3, 5).cuda().eval()
    load_official_checkpoint(elic, str(ROOT / "third_party/ELiCv1/model/SemanticKITTI/ELiCv1_K5.pt"))
    untrained = RENO(32, 3).cuda().eval()
    bxyz = _crop(frame_bxyz(str(SAMPLE), posq, False, "cuda"), posq, 10.0)
    with torch.no_grad():
        r, e, u = (m(bxyz, posq=posq)["bpp"].item() for m in (reno, elic, untrained))
    assert 1.0 <= r / e <= 1.25, (r, e)   # measured 2026-11-20: 1.104 / 1.049 / 1.044 at posQ 4 / 16 / 64
    assert r < 0.6 * u, (r, u)
