"""HB-67 skeleton-conditioned latent prior of the transform codec (GPU: TorchSparse convolutions).

* Gaussian unit bins sum to one.
* Checkerboard pass: a non-anchor latent never reaches any prediction (perturbing it changes only its own likelihood);
  an anchor latent reaches its non-anchor neighbours but no other anchor.
* The default (factorised) model is unchanged: latent_code is the upstream entropy bottleneck.
* The full model runs with both skeleton priors in training and test mode.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (TorchSparse)")


def _voxels(n: int, side: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.unique(torch.randint(0, side, (n, 3), generator=g), dim=0)
    from pcc.models.elic.morton import morton3_code
    return v[torch.argsort(morton3_code(v.long()))].int().cuda()


def test_gaussian_bins_sum_to_one():
    from pcc.models.transform.pcgcv2 import gaussian_bin_likelihood
    g = torch.Generator().manual_seed(0)
    mu = (torch.rand(50, 1, generator=g) * 4 - 2).cuda()
    sigma = (0.11 + torch.rand(50, 1, generator=g) * 5).cuda()
    k = torch.arange(-60, 61, dtype=torch.float32).cuda().unsqueeze(0)
    total = gaussian_bin_likelihood(mu + k, mu, sigma).sum(dim=1)
    assert torch.allclose(total, torch.ones_like(total), atol=1e-4)


def test_checkerboard_never_leaks_non_anchor_latents():
    from pcc.models.transform.pcgcv2 import SkeletonPrior
    torch.manual_seed(0)
    prior = SkeletonPrior(8, 16, checkerboard=True).cuda().eval()
    c3 = _voxels(1500, 14, seed=1)
    y = torch.randn(c3.shape[0], 8, device="cuda") * 2
    anchor = ((c3[:, 0] + c3[:, 1] + c3[:, 2]) & 1) == 0
    with torch.no_grad():
        _, lik0 = prior(y, c3, "round")
        j = int(torch.nonzero(~anchor)[0])
        y1 = y.clone(); y1[j] += 3.7
        _, lik1 = prior(y1, c3, "round")
        others = torch.ones(c3.shape[0], dtype=torch.bool, device="cuda"); others[j] = False
        assert torch.allclose(lik0[others], lik1[others], rtol=0, atol=1e-6)
        assert (lik0[j] - lik1[j]).abs().max() > 1e-4                 # its own likelihood does change
        i = int(torch.nonzero(anchor)[0])
        y2 = y.clone(); y2[i] += 3.7
        _, lik2 = prior(y2, c3, "round")
        other_anchors = anchor.clone(); other_anchors[i] = False
        assert torch.allclose(lik0[other_anchors], lik2[other_anchors], rtol=0, atol=1e-6)
        assert (lik0[~anchor] - lik2[~anchor]).abs().max() > 1e-6     # reaches the non-anchor neighbours


def test_factorised_default_unchanged():
    from pcc.models.transform import PCGCv2
    torch.manual_seed(0)
    model = PCGCv2().cuda().eval()
    assert model.latent_prior == "factorized" and not hasattr(model, "skeleton_prior")
    y = torch.randn(100, 8, device="cuda") * 3
    c3 = _voxels(300, 10, seed=2)[:100]
    a = model.latent_code(y, c3, "round")
    b = model.entropy_bottleneck(y, "round")
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@pytest.mark.parametrize("prior", ["skeleton", "skeleton_cb"])
def test_model_runs_with_skeleton_prior(prior):
    from pcc.models.transform import PCGCv2
    from pcc.models.transform.pcgcv2 import stage_bce_bits
    torch.manual_seed(0)
    model = PCGCv2(latent_prior=prior).cuda()
    q = _voxels(6000, 96, seed=3)
    info = dict(bitdepth=16, posq=4.0)
    out = model(q, info, training=True)
    bces = stage_bce_bits(out["stages"], out["gts"])
    loss = sum(bces) + (-torch.log2(out["likelihood"]).sum() / q.shape[0])
    loss.backward()
    assert torch.isfinite(loss)
    assert model.skeleton_prior.head.kernel.grad is not None
    model.eval()
    with torch.no_grad():
        out = model(q, info, training=False)
    assert out["likelihood"].shape == out["latent"].shape and bool((out["likelihood"] <= 1).all())
    assert out["rec"].shape[0] == q.shape[0]
