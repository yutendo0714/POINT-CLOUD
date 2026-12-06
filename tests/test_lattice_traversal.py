"""Voxel traversal along a ray (pcc.lattice.traversal): index arithmetic agrees with dense sampling."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcc.lattice.traversal import crossings, s_of_crossing, voxel_at  # noqa: E402


def test_traversal_matches_sampling():
    torch.manual_seed(0)
    N = 64
    o = torch.randn(N, 3, dtype=torch.float64) * torch.tensor([0.0, 0.0, 0.3], dtype=torch.float64)
    d = torch.randn(N, 3, dtype=torch.float64)
    d = d / d.norm(dim=1, keepdim=True)
    posq = 16.0
    s = torch.linspace(0.0, 3.0, 30001, dtype=torch.float64)[None].expand(N, -1)      # 0.1 mm steps
    vox = voxel_at(o[:, None], d[:, None], s, posq)                                     # (N, S, 3)
    change = (vox[:, 1:] - vox[:, :-1]).abs().sum(-1)                                  # faces crossed per step
    n_sampled = torch.cat([torch.zeros(N, 1, dtype=torch.long), change.cumsum(1)], 1)
    n_formula = crossings(o, d, s, posq)
    assert torch.equal(n_formula.long(), n_sampled)
    # the voxel itself changes at each crossing (or twice at once at an edge)
    assert ((vox[:, 1:] != vox[:, :-1]).any(-1) == (change > 0)).all()
    # the n-th crossing found by bisection is where the count first reaches n
    n = torch.full((N,), 5, dtype=torch.float64)
    s5 = s_of_crossing(o, d, n, posq, s_max=3.0)
    assert (crossings(o, d, s5, posq) >= 5).all()
    assert (crossings(o, d, s5 - 1e-9, posq) < 5).all()
