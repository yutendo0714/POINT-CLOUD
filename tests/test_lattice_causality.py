"""The lattice coder's inputs for a point must depend only on what the decoder has before that point (ANA-0010):
side information (motion, cones, start azimuths, step classes) and the voxels of the points decoded earlier.

For random targets, the positions of the target itself and of every point decoded after it are scrambled (side
information kept); the target's features must not change. Checked for every decoding order.
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402

FRAME = ROOT / "data/semantickitti/sequences/08/velodyne/000000.bin"
ROWS = ((1, (-3, -2, -1, 0, 1, 2)), (2, (-2, -1, 0, 1)), (-1, (-3, -2, -1, 0, 1, 2)), (-2, (-2, -1, 0, 1)))
ROWS_RASTER = ((1, (-3, -2, -1, 0, 1, 2)), (2, (-2, -1, 0, 1)))


def decode_rank(b, order):
    """Position of every point in the decoding order (pass, laser, firing index)."""
    laser, N = b["laser"], len(b["laser"])
    ar = torch.arange(N)
    newseg = torch.ones(N, dtype=torch.bool)
    newseg[1:] = laser[1:] != laser[:-1]
    idx_in = ar - torch.cummax(torch.where(newseg, ar, torch.zeros_like(ar)), 0).values
    pas = {"raster": torch.zeros_like(laser), "interleave2": laser % 2, "interleave_fire2": idx_in % 2}[order]
    key = pas * 10**9 + laser * 10**6 + ar
    rank = torch.empty(N, dtype=torch.long)
    rank[torch.argsort(key)] = torch.arange(N)
    return rank


@pytest.mark.skipif(not FRAME.exists(), reason="SemanticKITTI not available")
@pytest.mark.parametrize("order", ["raster", "interleave2", "interleave_fire2"])
def test_features_do_not_see_the_future(order):
    torch.manual_seed(0)
    b = collate([LatticeFrames([str(FRAME)])[0]])
    kw = dict(prev=4, nxt=4 if order == "interleave_fire2" else 0, rows_above=ROWS, order=order, planes=order == "raster",
              selfsim=order == "raster", hyp=order == "raster")
    ref = build_context(b, 16.0, **kw)
    rank = decode_rank(b, order)
    N = len(rank)
    for i in torch.randint(0, N, (6,)).tolist():
        later = rank >= rank[i]                                  # the target and everything decoded after it
        b2 = dict(b)
        p = b["p"].clone()
        p[later] = p[later] * (1.0 + 0.3 * torch.rand(int(later.sum()), 1, dtype=p.dtype)) \
            + 0.5 * torch.randn(int(later.sum()), 3, dtype=p.dtype)
        b2["p"] = p
        ctx = build_context(b2, 16.0, **kw)
        for k in ("f_slot", "f_glob", "lrhat", "ok") + (("ok_hyp", "ls_hyp") if "ok_hyp" in ref else ()):
            assert torch.equal(ref[k][i], ctx[k][i]), f"{order}: feature {k} of point {i} changed when later points moved"
        okk = ref["ok"][i]                                        # anchors read ls_nb only on valid slots
        assert torch.equal(ref["ls_nb"][i][okk], ctx["ls_nb"][i][okk]), f"{order}: ls_nb of point {i} changed"


def dyadic_pass(b, K):
    laser, N = b["laser"], len(b["laser"])
    ar = torch.arange(N)
    newseg = torch.ones(N, dtype=torch.bool)
    newseg[1:] = laser[1:] != laser[:-1]
    idx_in = ar - torch.cummax(torch.where(newseg, ar, torch.zeros_like(ar)), 0).values
    lvl = torch.zeros_like(idx_in)
    for l_ in range(1, K + 1):
        lvl = torch.where(idx_in % (1 << l_) == 0, torch.full_like(lvl, l_), lvl)
    return K - lvl


@pytest.mark.skipif(not FRAME.exists(), reason="SemanticKITTI not available")
@pytest.mark.parametrize("K", [2, 3])
def test_dyadic_parallel_and_causal(K):
    """HB-141: a point's features must not depend on later passes, on later lasers of its pass, or - in the finer
    passes - on any firing of its own laser and pass (those are decoded in parallel)."""
    torch.manual_seed(1)
    b = collate([LatticeFrames([str(FRAME)])[0]])
    order = f"dyadic{K}"
    kw = dict(prev=8, nxt=8, rows_above=ROWS_RASTER, order=order)
    ref = build_context(b, 16.0, **kw)
    pas = dyadic_pass(b, K)
    laser, N = b["laser"], len(b["laser"])
    ar = torch.arange(N)
    for i in torch.randint(0, N, (8,)).tolist():
        later = (pas > pas[i]) | ((pas == pas[i]) & (laser > laser[i])) | \
                ((pas == pas[i]) & (laser == laser[i]) & ((ar >= i) | (pas[i] > 0)))
        b2 = dict(b)
        p = b["p"].clone()
        p[later] = p[later] * (1.0 + 0.3 * torch.rand(int(later.sum()), 1, dtype=p.dtype)) \
            + 0.5 * torch.randn(int(later.sum()), 3, dtype=p.dtype)
        b2["p"] = p
        ctx = build_context(b2, 16.0, **kw)
        for k in ("f_slot", "f_glob", "lrhat", "ok"):
            assert torch.equal(ref[k][i], ctx[k][i]), f"{order}: feature {k} of point {i} (pass {int(pas[i])}) changed"
        okk = ref["ok"][i]
        assert torch.equal(ref["ls_nb"][i][okk], ctx["ls_nb"][i][okk]), f"{order}: ls_nb of point {i} changed"


@pytest.mark.skipif(not FRAME.exists(), reason="SemanticKITTI not available")
def test_sectors_are_independent():
    """HB-151 (2026-12-11): with the scan cut into azimuth sectors decoded in parallel, a point's features must not
    depend on the points of other sectors (scrambled here, side information kept) - in addition to the raster
    causality within its sector. With the median azimuth predictor the features are bit-identical; the Kalman
    predictor's weights come from a cumulative sum over the whole array, so other sectors change them by float rounding
    (1e-16, amplified in the plane intersections at grazing angles) - the real codec works on local arrays."""
    import math
    torch.manual_seed(1)
    b = collate([LatticeFrames([str(FRAME)])[0]])
    S = 8
    kw = dict(prev=4, rows_above=ROWS_RASTER, order="raster", planes=True, selfsim=True, hyp=True, sectors=S,
              azpred="median", lateral=True, target="voxseg")
    ref = build_context(b, 16.0, **kw)
    nom = b["th0"] + math.radians(0.09) * b["u"]
    sec = torch.floor(S * torch.remainder(nom - math.pi, 2 * math.pi) / (2 * math.pi)).long().clamp(0, S - 1)
    for s_ in (0, 3, 7):
        other = sec != s_
        b2 = dict(b)
        p = b["p"].clone()
        p[other] = p[other] * (1.0 + 0.3 * torch.rand(int(other.sum()), 1, dtype=p.dtype)) \
            + 0.5 * torch.randn(int(other.sum()), 3, dtype=p.dtype)
        b2["p"] = p
        ctx = build_context(b2, 16.0, **kw)
        idx = torch.where(sec == s_)[0]
        for k in ("f_slot", "f_glob", "lrhat", "ok", "ok_hyp", "lat_f"):
            assert torch.equal(ref[k][idx], ctx[k][idx]), f"sector {s_}: feature {k} changed when other sectors moved"
        okh = ref["ok_hyp"][idx]                                  # read only where valid
        assert torch.equal(ref["ls_hyp"][idx][okh], ctx["ls_hyp"][idx][okh]), f"sector {s_}: ls_hyp changed"
        oka = ref["ok"][idx]
        assert torch.equal(ref["ls_nb"][idx][oka], ctx["ls_nb"][idx][oka]), f"sector {s_}: ls_nb changed"
