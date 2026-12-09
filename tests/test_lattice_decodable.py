"""The decoder knows the decoded voxels, not the points inside them (2026-12-10, after the neighbour-surprise leak).

Moving every point inside its own voxel (all voxels unchanged) must not change any feature of any point - the causality
test (tests/test_lattice_causality.py) only scrambles the target and the points decoded after it, so a feature that read
an earlier neighbour's sub-voxel position went unnoticed. The targets (lo / hi, lateral classes) may change; features
may not. Also run on the neighbour-surprise feature (with_feedback), which used true positions until 2026-12-10.
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402

FRAME = ROOT / "data/semantickitti/sequences/08/velodyne/000000.bin"
# lat_f is not in the list on purpose: the lattice coder transmits more than the voxel set - each point's ray voxel vp
# (the range symbol: the voxel the predicted ray is in at the point's depth, which depends on where the point sits along
# the ray) is decoded before its lateral correction. lat_f uses the target's own vp and the previous firing's correction
# (true voxel - vp), both decoded by then (the real codec builds them from st.vp / st.vt). Moving a point inside its voxel
# changes vp, so lat_f legitimately changes.
FEATURES = ("f_slot", "f_glob", "lrhat", "ok", "ls_hyp", "ok_hyp")


def jitter_in_voxel(p: torch.Tensor, q: float, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.round((p * 1000.0 + OFF_MM) / q)
    off = (torch.rand(p.shape, generator=g, dtype=p.dtype) - 0.5) * 0.9          # within +-0.45 voxel of the centre
    return ((v + off) * q - OFF_MM) / 1000.0


@pytest.mark.skipif(not FRAME.exists(), reason="SemanticKITTI not available")
@pytest.mark.parametrize("q", [4.0, 64.0])
@pytest.mark.parametrize("kw", [
    dict(prev=8, rows_above=((1, (-3, -2, -1, 0, 1, 2)), (2, (-2, -1, 0, 1))), target="voxseg", lateral=True,
         azpred="kalman"),
    dict(prev=4, rows_above=((1, (-3, -2, -1, 0, 1, 2)), (2, (-2, -1, 0, 1))), hyp=True, planes=True),
])
def test_features_ignore_subvoxel_positions(q, kw):
    b = collate([LatticeFrames([str(FRAME)])[0]])
    ref = build_context(b, q, **kw)
    b2 = dict(b)
    b2["p"] = jitter_in_voxel(b["p"], q)
    ctx = build_context(b2, q, **kw)
    for k in FEATURES:
        if k in ref:
            a, c = ref[k], ctx[k]
            same = torch.equal(torch.nan_to_num(a.double(), nan=-7.0), torch.nan_to_num(c.double(), nan=-7.0))
            assert same, f"feature {k} changed when points moved inside their voxels (posQ {q})"


@pytest.mark.skipif(not FRAME.exists(), reason="SemanticKITTI not available")
def test_feedback_feature_is_decodable():
    import train_lattice as T
    base, bkw = T.load_fb_base("EXP-0143", "cpu")
    kw = dict(prev=8, rows_above=((1, (-3, -2, -1, 0, 1, 2)), (2, (-2, -1, 0, 1))))
    b = collate([LatticeFrames([str(FRAME)])[0]])
    q = 16.0
    with torch.no_grad():
        ref = T.with_feedback(build_context(b, q, **kw), (base, bkw), b, q, kw)["f_slot"]
        b2 = dict(b)
        b2["p"] = jitter_in_voxel(b["p"], q)
        new = T.with_feedback(build_context(b2, q, **kw), (base, bkw), b2, q, kw)["f_slot"]
    assert torch.equal(ref, new), "the neighbour-surprise feature reads sub-voxel positions"
