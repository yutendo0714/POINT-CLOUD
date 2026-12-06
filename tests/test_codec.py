"""Real entropy coding round trip (encode -> decode) with and without context modules."""
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "third_party" / "ELiCv1"
SAMPLE = UP / "data" / "SemanticKITTIExample" / "sample_0001.ply"
CKPT = UP / "model" / "SemanticKITTI" / "ELiCv1_K5.pt"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _crop(bxyz: torch.Tensor, posq: int, radius_m: float) -> torch.Tensor:
    """Keep points within `radius_m` (xy) of the sensor -> small frames keep GPU memory low."""
    from pcc.models.elic import SENSOR_OFFSET_MM

    o = SENSOR_OFFSET_MM / posq
    d = (bxyz[:, 1:3].float() - o) * posq / 1000.0
    return bxyz[(d.norm(dim=1) < radius_m)]


def _model(ctx):
    from pcc.models.elic import load_official_checkpoint
    from pcc.models.factory import build_model

    m = build_model(dict(channels=32, kernel_size=3, K=5, ctx=ctx)).cuda().eval()
    load_official_checkpoint(m, str(CKPT))
    if ctx:  # make the context modules non-trivial (zero-init would make them the identity)
        torch.manual_seed(0)
        for core in m.BoE:
            for mod in (core.ctx_s0, core.ctx_s1):
                if mod is None:
                    continue
                for p in mod.parameters():
                    if p.dim() > 1 and p.abs().sum() == 0:
                        torch.nn.init.normal_(p, std=0.05)
    return m


@pytest.mark.parametrize("ctx", [None,
                                 dict(name="gfa3d", min_bitdepth=11, select="cos", degree="feature", k_mean=12),
                                 dict(name="gfa3d", min_bitdepth=11, select="cos", degree="parent_bits", k_mean=12),
                                 dict(name="spe", min_bitdepth=11)])
@pytest.mark.parametrize("posq", [16, 4])
def test_roundtrip(ctx, posq):
    from pcc.coding.codec import roundtrip
    from pcc.engine.evaluate import frame_bxyz

    torch.cuda.set_per_process_memory_fraction(0.25)
    bxyz = _crop(frame_bxyz(str(SAMPLE), posq, False, "cuda"), posq, radius_m=15.0)
    r = roundtrip(_model(ctx), bxyz, posq)
    assert r["exact"], r
    # actual bitstream is within 1% (+ header) of the model's estimated rate
    assert r["bpp"] <= r["est_bpp"] * 1.01 + 0.05, r


@pytest.mark.parametrize("ctx", [None, dict(name="gfa3d", min_bitdepth=11, where=["s0", "s1"], select="dist_all")])
def test_roundtrip_parity_grouping(ctx):
    """HB-48 (ELiCv2-style octant grouping {1,2,4,7} | {0,3,5,6}): real coding stays exactly decodable."""
    from pcc.coding.codec import roundtrip
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.elic import load_official_checkpoint
    from pcc.models.factory import build_model

    m = build_model(dict(channels=32, kernel_size=3, K=5, ctx=ctx, octant_grouping="parity")).cuda().eval()
    load_official_checkpoint(m, str(CKPT))   # weights trained for the nibble split: rate is worse, decoding exact
    bxyz = _crop(frame_bxyz(str(SAMPLE), 16, False, "cuda"), 16, 20.0)
    r = roundtrip(m, bxyz, 16)
    assert r["exact"], r
