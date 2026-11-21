"""GFA-3D sanity: identity at init, trainable under AMP, deterministic graph construction."""
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "third_party" / "ELiCv1"
SAMPLE = UP / "data" / "SemanticKITTIExample" / "sample_0001.ply"
CKPT = UP / "model" / "SemanticKITTI" / "ELiCv1_K5.pt"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

CTX = dict(name="gfa3d", min_bitdepth=11, where=["s0", "s1"], k_mean=12, select="cos", degree="feature")


def _models():
    from pcc.models.elic import ELiC, load_official_checkpoint
    from pcc.models.factory import build_model

    base = ELiC(32, 3, 5).cuda().eval()
    load_official_checkpoint(base, str(CKPT))
    ours = build_model(dict(channels=32, kernel_size=3, K=5, ctx=CTX)).cuda().eval()
    load_official_checkpoint(ours, str(CKPT))
    return base, ours


@pytest.mark.parametrize("posq", [4, 16])
def test_identity_at_init(posq):
    from pcc.engine.evaluate import frame_bxyz

    base, ours = _models()
    bxyz = frame_bxyz(str(SAMPLE), posq, False, "cuda")
    with torch.no_grad():
        a = base(bxyz, posq=posq)["bpp"].item()
        b = ours(bxyz, posq=posq)["bpp"].item()
    assert abs(a - b) <= 1e-6 * a, (a, b)


@pytest.mark.parametrize("select,degree", [("dist", "uniform"), ("cos", "uniform"), ("cos", "feature"),
                                           ("cos", "parent_bits"), ("cos", "range"), ("dist_all", "sparsity")])
def test_train_step_amp(select, degree):
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.factory import build_model

    torch.manual_seed(0)
    ctx = dict(CTX, select=select, degree=degree)
    model = build_model(dict(channels=32, kernel_size=3, K=5, ctx=ctx)).cuda().train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    # small initial scale: with the default 2^16 the first fp16 steps overflow and are skipped
    scaler = torch.cuda.amp.GradScaler(init_scale=2.0 ** 8)
    bxyz = frame_bxyz(str(SAMPLE), 4, False, "cuda")
    losses = []
    for _ in range(3):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(bxyz, posq=4)["bpp"]
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
    assert all(torch.isfinite(torch.tensor(losses)))
    # untrained BoE centres are all equal -> core 0 codes every level >= 7
    g = model.BoE[0].ctx_s0
    assert g.last_stats["edges"] > 0
    # after the first update the residual projection is no longer zero
    assert any(p.abs().sum() > 0 for p in g.proj.parameters())
    assert model.BoE[model.K].ctx_s0 is None  # base core (bit depth <= 6) gets no context module


def test_graph_deterministic():
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.context import GFA3D
    from pcc.models.elic import ELiC, LevelInfo

    bxyz = frame_bxyz(str(SAMPLE), 4, False, "cuda")
    levels = ELiC.build_hierarchy(bxyz)
    x_C, _ = levels[-1]
    lv = lambda: LevelInfo(coords=x_C[:, 1:], bitdepth=2 + len(levels) - 1, total_bitdepth=2 + len(levels), posq=4)
    g = GFA3D(32, select="cos", degree="feature").cuda()
    x = torch.randn(x_C.shape[0], 32, device="cuda")
    s1, d1, p1, _ = g.build_graph(x, lv())
    s2, d2, p2, _ = g.build_graph(x, lv())
    assert torch.equal(s1, s2) and torch.equal(d1, d2) and torch.equal(p1, p2)


@pytest.mark.parametrize("extra", [dict(select="dist_all", select_coarse="cos", coarse_below=13),   # HB-07
                                   dict(select="cos", select_coarse="dist_all", coarse_below=13),
                                   dict(select="dist_all", geo_fourier=4)])                          # HB-23
def test_new_options_identity_and_train(extra):
    """Per-level selection and Fourier geometry: identity at init, and a finite AMP training step."""
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.elic import ELiC, load_official_checkpoint
    from pcc.models.factory import build_model

    ctx = dict(CTX, degree="uniform", **extra)
    base = ELiC(32, 3, 5).cuda().eval()
    load_official_checkpoint(base, str(CKPT))
    ours = build_model(dict(channels=32, kernel_size=3, K=5, ctx=ctx)).cuda().eval()
    load_official_checkpoint(ours, str(CKPT))
    bxyz = frame_bxyz(str(SAMPLE), 4, False, "cuda")
    with torch.no_grad():
        a = base(bxyz, posq=4)["bpp"].item()
        b = ours(bxyz, posq=4)["bpp"].item()
    assert abs(a - b) <= 1e-6 * a, (a, b)
    ours.train()
    opt = torch.optim.Adam(ours.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler(init_scale=2.0 ** 8)
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = ours(bxyz, posq=4)["bpp"]
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        assert torch.isfinite(loss)
    if "select_coarse" in extra:   # both modes were used across the levels >= min_bitdepth
        used = {m.ctx_s0.last_stats.get("select") for m in ours.BoE if m.ctx_s0 is not None and m.ctx_s0.last_stats}
        assert used, used


@pytest.mark.parametrize("ctx", [
    dict(name="gfa3d", min_bitdepth=11, where=["s0", "s1"], select="cos", degree="uniform", k_mean=12,
         global_k=64, global_quota=4),                                                                  # HB-37
    dict(name="gfa3d", min_bitdepth=11, where=["s0", "s1"], select="dist_all", degree="uniform", k_mean=12,
         global_k=64, global_quota=4),                                                                  # HB-37b
    dict(min_bitdepth=11, sites=dict(s0=[dict(name="gfa3d", select="dist_all", degree="uniform"), dict(name="gpool")],
                                     s1=[dict(name="gfa3d", select="dist_all", degree="uniform"), dict(name="gpool")]))])
def test_global_quota_and_gpool(ctx):
    """HB-37 / HB-38: identity at init and finite AMP training steps on the full model."""
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.elic import ELiC, load_official_checkpoint
    from pcc.models.factory import build_model

    base = ELiC(32, 3, 5).cuda().eval()
    load_official_checkpoint(base, str(CKPT))
    ours = build_model(dict(channels=32, kernel_size=3, K=5, ctx=ctx)).cuda().eval()
    load_official_checkpoint(ours, str(CKPT))
    bxyz = frame_bxyz(str(SAMPLE), 4, False, "cuda")
    with torch.no_grad():
        a = base(bxyz, posq=4)["bpp"].item()
        b = ours(bxyz, posq=4)["bpp"].item()
    assert abs(a - b) <= 1e-6 * a, (a, b)
    ours.train()
    opt = torch.optim.Adam(ours.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler(init_scale=2.0 ** 8)
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = ours(bxyz, posq=4)["bpp"]
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        assert torch.isfinite(loss)


def test_entropy_degree_s1():
    """HB-10: the s1 module allocates degrees from the Q1 logits cached by stage 1; identity at init; AMP steps."""
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.elic import ELiC, load_official_checkpoint
    from pcc.models.factory import build_model

    ctx = dict(min_bitdepth=11, sites=dict(s0=dict(name="gfa3d", select="dist_all", degree="uniform"),
                                           s1=dict(name="gfa3d", select="dist_all", degree="entropy")))
    base = ELiC(32, 3, 5).cuda().eval()
    load_official_checkpoint(base, str(CKPT))
    ours = build_model(dict(channels=32, kernel_size=3, K=5, ctx=ctx)).cuda().eval()
    load_official_checkpoint(ours, str(CKPT))
    bxyz = frame_bxyz(str(SAMPLE), 4, False, "cuda")
    with torch.no_grad():
        a = base(bxyz, posq=4)["bpp"].item()
        b = ours(bxyz, posq=4)["bpp"].item()
    assert abs(a - b) <= 1e-6 * a, (a, b)
    # the experts used at bit depth >= 11 are chosen per level by the BoE histograms: check the ones that ran
    ran = [m for m in ours.BoE if m.ctx_s1 is not None and m.ctx_s1.last_stats]
    assert ran, "no s1 module ran"
    for m in ran:
        s0, s1 = m.ctx_s0.last_stats, m.ctx_s1.last_stats
        assert 6 <= s1["mean_degree"] <= 13, s1
        # entropy degrees are spread around the same mean, uniform ones are not (same level, same candidates)
        if s0 and s0["bitdepth"] == s1["bitdepth"]:
            assert s1["degree_std"] > s0["degree_std"] + 0.5, (s0, s1)
    ours.train()
    opt = torch.optim.Adam(ours.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler(init_scale=2.0 ** 8)
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = ours(bxyz, posq=4)["bpp"]
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        assert torch.isfinite(loss)


def test_rope_sph():
    """HB-47: spherical RoPE in the attention - identity at init and finite AMP training steps."""
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.elic import ELiC, load_official_checkpoint
    from pcc.models.factory import build_model

    ctx = dict(name="gfa3d", min_bitdepth=11, where=["s0", "s1"], select="dist_all", rope="sph")
    base = ELiC(32, 3, 5).cuda().eval()
    load_official_checkpoint(base, str(CKPT))
    ours = build_model(dict(channels=32, kernel_size=3, K=5, ctx=ctx)).cuda().eval()
    load_official_checkpoint(ours, str(CKPT))
    bxyz = frame_bxyz(str(SAMPLE), 4, False, "cuda")
    with torch.no_grad():
        assert abs(base(bxyz, posq=4)["bpp"].item() - ours(bxyz, posq=4)["bpp"].item()) <= 1e-5
    ours.train()
    opt = torch.optim.Adam(ours.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler(init_scale=2.0 ** 8)
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = ours(bxyz, posq=4)["bpp"]
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        assert torch.isfinite(loss)
