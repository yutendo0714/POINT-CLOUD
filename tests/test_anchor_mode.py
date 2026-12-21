"""anchor_mode (2026-12-21, the review of 12-21 section 3.1, ANA-0026): the centre's base and the offset's constraint of the
neighbour components, separately. The default and anchor_free are unchanged."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.model import LatticeRangeModel  # noqa: E402

N_SLOTS, N_HYP = 6, 4


def model(**kw):
    torch.manual_seed(0)
    return LatticeRangeModel(N_SLOTS, width=32, depth=1, anchors=True, n_hyp=N_HYP, **kw)


def inputs():
    g = torch.Generator().manual_seed(1)
    S = N_SLOTS + N_HYP
    ha = torch.randn(7, 3 * S, generator=g, dtype=torch.float64) * 3.0
    lsA = torch.randn(7, S, generator=g, dtype=torch.float64) + 3.0
    lrhat = torch.randn(7, generator=g, dtype=torch.float64) + 3.0
    return ha, lsA, lrhat


def test_default_and_anchor_free_unchanged():
    ha, lsA, lrhat = inputs()
    S = N_SLOTS + N_HYP
    mu = model().anchor_mu(ha, lsA, lrhat)
    assert torch.allclose(mu, lsA + 0.01 * torch.tanh(ha[:, S:2 * S]))
    mf = model(anchor_free=True).anchor_mu(ha, lsA, lrhat)
    assert torch.allclose(mf[:, :N_SLOTS], lrhat[:, None] + ha[:, S:S + N_SLOTS])
    assert torch.allclose(mf[:, N_SLOTS:], mu[:, N_SLOTS:])


def test_pred_bounded_and_neighbor_free():
    ha, lsA, lrhat = inputs()
    S = N_SLOTS + N_HYP
    mu = model().anchor_mu(ha, lsA, lrhat)
    mp = model(anchor_mode="pred_bounded").anchor_mu(ha, lsA, lrhat)
    assert torch.allclose(mp[:, :N_SLOTS], lrhat[:, None] + 0.01 * torch.tanh(ha[:, S:S + N_SLOTS]))
    assert (mp[:, :N_SLOTS] - lrhat[:, None]).abs().max() <= 0.01 + 1e-12      # bounded around the base prediction
    assert torch.allclose(mp[:, N_SLOTS:], mu[:, N_SLOTS:])                     # the hypotheses as the default
    mn = model(anchor_mode="neighbor_free").anchor_mu(ha, lsA, lrhat)
    assert torch.allclose(mn[:, :N_SLOTS], lsA[:, :N_SLOTS] + ha[:, S:S + N_SLOTS])
    assert torch.allclose(mn[:, N_SLOTS:], mu[:, N_SLOTS:])


def test_exclusive_and_unknown():
    with pytest.raises(AssertionError):
        model(anchor_mode="pred_bounded", anchor_free=True)
    with pytest.raises(AssertionError):
        model(anchor_mode="free")
