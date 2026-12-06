"""Node-group split of the coding stages (EXP-0130-, ADR-0011): Q1(A) -> Q1(B) -> Q2(A) -> Q2(B).

Checks: the group rules depend on decoded coordinates only; an untrained split model codes exactly like the unsplit
one; group B's logits read group A's symbols of the stage but never group B's own (perturbation test at the core);
the real codec decodes split models exactly.
"""
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "third_party" / "ELiCv1"
SAMPLE = UP / "data" / "SemanticKITTIExample" / "sample_0001.ply"
CKPT = UP / "model" / "SemanticKITTI" / "ELiCv1_K5.pt"
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

W1 = dict(min_bitdepth=11, sites=dict(
    s0=[dict(name="gfa_window", order="morton", geometry="rope"), dict(name="gfa_window", order="scan", geometry="rope")],
    s1=[dict(name="gfa_window", order="morton", geometry="rope"), dict(name="gfa_window", order="scan", geometry="rope")]))
SPLIT_CTX = [dict(name="gfa_window", order="morton", geometry="rope")]


def test_split_groups_rules():
    from pcc.models.elic.model import split_groups

    g = torch.Generator().manual_seed(0)
    c = torch.randint(0, 1 << 12, (5000, 3), generator=g)
    m = split_groups(c, "morton")
    assert m.tolist()[:6] == [False, True, False, True, False, True]
    ch = split_groups(c, "checker")
    assert torch.equal(ch, c.sum(1) % 2 == 1)
    r = split_groups(c, "random")
    assert 0.45 < r.float().mean().item() < 0.55
    assert 0.4 < (r == ch).float().mean().item() < 0.6        # not the checkerboard in disguise
    assert torch.equal(r, split_groups(c.clone(), "random"))  # deterministic
    with pytest.raises(ValueError):
        split_groups(c, "nope")


def _crop(bxyz, posq, radius_m):
    from pcc.models.elic import SENSOR_OFFSET_MM

    o = SENSOR_OFFSET_MM / posq
    d = (bxyz[:, 1:3].float() - o) * posq / 1000.0
    return bxyz[(d.norm(dim=1) < radius_m)]


def _build(**kw):
    from pcc.models.factory import build_model

    torch.manual_seed(0)
    return build_model(dict(channels=32, kernel_size=3, K=5, **kw)).cuda().eval()


def _randomise_split_heads(m, std=0.05):
    torch.manual_seed(1)
    for core in m.BoE:
        for head in (core.split_q1, core.split_q2):
            if head is None:
                continue
            for p in head.parameters():
                if p.abs().sum() == 0:
                    torch.nn.init.normal_(p, std=std)


@cuda
@pytest.mark.parametrize("rule", ["morton", "checker"])
def test_untrained_split_equals_unsplit(rule):
    from pcc.engine.evaluate import frame_bxyz

    torch.cuda.set_per_process_memory_fraction(0.25)
    bxyz = _crop(frame_bxyz(str(SAMPLE), 4, False, "cuda"), 4, 15.0)
    ref = _build(ctx=W1, octant_grouping="parity")
    spl = _build(ctx=W1, octant_grouping="parity", node_split=dict(rule=rule, ctx=SPLIT_CTX))
    shared = {k: v for k, v in spl.state_dict().items() if ".split_q" not in k}
    assert all(torch.equal(v, ref.state_dict()[k]) for k, v in shared.items())  # same init for shared weights
    assert set(ref.state_dict()) == set(shared)
    with torch.no_grad():
        a = ref(bxyz, posq=4, return_details=True)
        b = spl(bxyz, posq=4, return_details=True)
    assert abs(a["bits"].item() - b["bits"].item()) <= 1e-5 * a["bits"].item()
    gb = [lv["group_b"] for lv in b["levels"]]
    assert all(g is None for lv, g in zip(b["levels"], gb) if lv["bitdepth"] < 11)
    assert all(g is not None and 0.3 < g.float().mean().item() < 0.7 for lv, g in zip(b["levels"], gb)
               if lv["bitdepth"] >= 11)


@cuda
@pytest.mark.parametrize("inject", [True, False])
def test_group_b_never_reads_its_own_symbols(inject):
    """Perturb one group's symbols at one level and see which logits move (core-level, randomised split heads)."""
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.elic.model import split_occupancy

    torch.cuda.set_per_process_memory_fraction(0.25)
    m = _build(ctx=W1, octant_grouping="parity", node_split=dict(rule="morton", ctx=SPLIT_CTX, inject=inject))
    _randomise_split_heads(m)
    bxyz = _crop(frame_bxyz(str(SAMPLE), 4, False, "cuda"), 4, 15.0)
    levels = m.build_hierarchy(bxyz)
    B = 2 + len(levels)
    i = 12 - 2                                   # bit depth 12
    x_C, x_O = levels[i]
    s0, s1 = split_occupancy(x_O, "parity", m.occ_lut)
    core = m.BoE[0]
    feats_prop = torch.randn(x_C.shape[0], 32, device="cuda")
    split = m.split_for_level(core, x_C, 12, B, 4.0, None, None)
    mask = split[0]
    from pcc.models.elic import LevelInfo

    def logits(q1, q2):
        level = LevelInfo(coords=x_C[:, 1:], bitdepth=12, total_bitdepth=B, posq=4.0)
        sp = (mask, level)
        x, lg0 = core.stage1(x_C, feats_prop, level)
        lg0 = core.split_logits(0, x, q1, mask, level, lg0)
        x, lg1 = core.stage2(x, q1, level)
        lg1 = core.split_logits(1, x, q2, mask, level, lg1)
        del sp
        return lg0, lg1

    with torch.no_grad():
        l0, l1 = logits(s0, s1)
        flip = lambda s, sel: torch.where(sel, (s + 5) % 16, s)  # noqa: E731
        # group B's own symbols of a stage never change that stage's logits
        a0, a1 = logits(flip(s0, mask), s1)
        assert torch.allclose(a0, l0)
        b0, b1 = logits(s0, flip(s1, mask))
        assert torch.allclose(b0, l0) and torch.allclose(b1, l1)
        # group A's symbols move group B's logits (only when injected) and never group A's own
        c0, c1 = logits(flip(s0, ~mask), s1)
        assert torch.allclose(c0[~mask], l0[~mask])
        moved = (c0[mask] - l0[mask]).abs().max().item() > 1e-4
        assert moved == inject
        d0, d1 = logits(s0, flip(s1, ~mask))
        assert torch.allclose(d0, l0) and torch.allclose(d1[~mask], l1[~mask])
        assert ((d1[mask] - l1[mask]).abs().max().item() > 1e-4) == inject


@cuda
@pytest.mark.parametrize("rule,ctx", [("morton", SPLIT_CTX), ("checker", None)])
def test_roundtrip_node_split(rule, ctx):
    from pcc.coding.codec import roundtrip
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.elic import load_official_checkpoint

    torch.cuda.set_per_process_memory_fraction(0.25)
    m = _build(octant_grouping="parity", node_split=dict(rule=rule, ctx=ctx, min_bitdepth=9))
    load_official_checkpoint(m, str(CKPT))
    _randomise_split_heads(m, std=0.02)
    bxyz = _crop(frame_bxyz(str(SAMPLE), 16, False, "cuda"), 16, 20.0)
    r = roundtrip(m, bxyz, 16)
    assert r["exact"], r
    assert r["bpp"] <= r["est_bpp"] * 1.01 + 0.05, r
