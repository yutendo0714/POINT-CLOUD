"""The TorchSparse port of PCGCv2 reproduces the official MinkowskiEngine model (official weights).

Reference: scripts/analysis/pcgcv2_reference.py (ME 0.5.4, CPU) -> outputs/tests/pcgcv2_ref.npz. Compared in scale
units and by voxel (ME and the port order voxels differently). TF32 is turned off (TorchSparse enables it by
default on sm >= 80), as for the offset-network port.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
REF = ROOT / "outputs/tests/pcgcv2_ref.npz"
CKPT = "/dpl/pcgcv2/ckpts/ckpts/r3_0.10bpp.pth"
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and REF.exists() and Path(CKPT).exists()),
                                reason="needs CUDA, the ME reference and the official checkpoint")


def _key(c: np.ndarray) -> np.ndarray:
    c = c.astype(np.int64)
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def _match(c_ref, v_ref, c_our, v_our):
    """Values of the port at the reference voxels (sets must be equal)."""
    kr, ko = _key(c_ref), _key(c_our)
    assert len(kr) == len(ko) and set(kr.tolist()) == set(ko.tolist()), (len(kr), len(ko))
    order = {k: i for i, k in enumerate(ko.tolist())}
    return v_ref, v_our[[order[k] for k in kr.tolist()]]


@pytest.fixture(scope="module")
def port():
    import torchsparse.backends
    from pcc.models.elic.morton import morton3_code
    from pcc.models.transform import PCGCv2, load_official_pcgcv2

    torchsparse.backends.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref = dict(np.load(REF))
    model = PCGCv2().cuda().eval()
    load_official_pcgcv2(model, CKPT)
    q = torch.from_numpy(ref["x"]).cuda().int()
    q = q[torch.argsort(morton3_code(q.long()))]
    return model, ref, q


def test_encoder_and_entropy_model(port):
    model, ref, q = port
    with torch.no_grad():
        (c3, y), (c2, _), (c1, _) = model.encode(q)
        lik = model.entropy_bottleneck.likelihood(y)
    r, o = _match(ref["latent_coords"], ref["latent_feats"], c3.cpu().numpy(), y.cpu().numpy())
    assert np.abs(r - o).max() < 1e-3 * max(1.0, np.abs(r).max()), np.abs(r - o).max()
    # the entropy model on the reference latent itself: the likelihood of a unit bin jumps between ~0 and ~1 when
    # a value sits at +-0.5 of a near-delta channel, so latents equal to float precision can still differ there
    with torch.no_grad():
        lik_ref_in = model.entropy_bottleneck.likelihood(torch.from_numpy(ref["latent_feats"]).cuda()).cpu().numpy()
    # upstream's sign trick returns 0 (clamped to 1e-9) at an exact tie of the lower / upper logits, where the bin holds
    # (almost) all mass; the port returns the true ~1 there (2 of 95,536 values on this frame)
    tie = (ref["latent_likelihood"] <= 1.5e-9) & (lik_ref_in > 0.5)
    assert tie.sum() <= 10, int(tie.sum())
    d = np.abs(np.maximum(lik_ref_in, 1e-9) - ref["latent_likelihood"])
    assert d[~tie].max() < 1e-5, d[~tie].max()
    assert set(_key(ref["scale2"]).tolist()) == set(_key(c2.cpu().numpy()).tolist())
    assert set(_key(ref["scale1"]).tolist()) == set(_key(c1.cpu().numpy()).tolist())


def test_decoder_stages_and_reconstruction(port):
    model, ref, q = port
    with torch.no_grad():
        (c3, y), (c2, _), (c1, _) = model.encode(q)
        # the reference latent, in the port's (Morton) voxel order: isolates the decoder
        kr = _key(ref["latent_coords"])
        ko = _key(c3.cpu().numpy())
        pos = {k: i for i, k in enumerate(kr.tolist())}
        y = torch.from_numpy(ref["latent_feats"][[pos[k] for k in ko.tolist()]]).cuda()
        nums = [len(c2), len(c1), len(q)]
        stages, rec = model.decode(c3, y, nums, [c2, c1, q])
        _, rec_test = model.decode(c3, y, nums, None)
    for i, (c, logits) in enumerate(stages):
        r, o = _match(ref[f"stage{i}_coords"], ref[f"stage{i}_logits"], c.cpu().numpy(), logits.cpu().numpy())
        assert np.abs(r - o).max() < 2e-3 * max(1.0, np.abs(r).max()), (i, np.abs(r - o).max())
    assert set(_key(ref["rec_train"]).tolist()) == set(_key(rec.cpu().numpy()).tolist())
    a, b = set(_key(ref["rec_test"]).tolist()), set(_key(rec_test.cpu().numpy()).tolist())
    assert len(a ^ b) <= 2, len(a ^ b)      # top-k ties at float precision only


def test_context_hooks_identity_at_init(port):
    """With zero-initialised GFA-3D modules at every site, the port's outputs are unchanged."""
    from pcc.models.factory import build_model
    from pcc.models.transform import load_official_pcgcv2

    model, ref, q = port
    ctx_model = build_model(dict(name="transform", ctx=dict(name="gfa3d", select="dist_all", degree="uniform", k_mean=12),
                                 ctx_where=["enc0", "enc1", "enc2", "dec0", "dec1", "dec2"])).cuda().eval()
    load_official_pcgcv2(ctx_model, CKPT)
    info = dict(bitdepth=16, posq=4.0)
    with torch.no_grad():
        a = model(q, info, training=False)
        b = ctx_model(q, info, training=False)
    assert torch.equal(a["latent"], b["latent"])
    assert torch.equal(a["rec"], b["rec"])
