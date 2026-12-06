"""Window GFA (ADR-0009): layout, agreement with a per-query reference, quotas, identity at init, AMP steps."""
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "third_party" / "ELiCv1"
SAMPLE = UP / "data" / "SemanticKITTIExample" / "sample_0001.ply"
CKPT = UP / "model" / "SemanticKITTI" / "ELiCv1_K5.pt"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class FakeLevel:
    def __init__(self, coords, origin, bitdepth=15):
        self.coords, self._origin, self.bitdepth, self.cache = coords, origin, bitdepth, {}

    def origin(self):
        return self._origin


def _finest_level():
    from pcc.engine.evaluate import frame_bxyz
    from pcc.models.elic import ELiC, LevelInfo

    bxyz = frame_bxyz(str(SAMPLE), 4, False, "cuda")
    levels = ELiC.build_hierarchy(bxyz)
    x_C, _ = levels[-1]
    return LevelInfo(coords=x_C[:, 1:].contiguous(), bitdepth=1 + len(levels), total_bitdepth=2 + len(levels), posq=4)


@pytest.mark.parametrize("order", ["morton", "scan", "morton_shift"])
def test_layout_windows(order):
    from pcc.models.context.gfa_window import build_layout

    lv = _finest_level()
    N, P, span = lv.coords.shape[0], 64, 32
    lay = build_layout(lv.coords, lv.origin(), order, P, span, 0.4, 2, 15)
    q = lay["q_idx"].reshape(-1)
    seq = q[q >= 0]
    assert seq.numel() == N and torch.equal(torch.sort(seq).values, torch.arange(N, device="cuda"))
    if order == "morton":
        assert lay["perm"] is None and torch.equal(seq, torch.arange(N, device="cuda"))
    else:
        assert torch.equal(seq, lay["perm"]) and torch.equal(seq[lay["inv"]], torch.arange(N, device="cuda"))
    padded = torch.cat([torch.full((span,), -1, device="cuda"), seq,
                        torch.full((lay["Wn"] * P - N + span,), -1, device="cuda")])
    for w in [0, 1, lay["Wn"] // 2, lay["Wn"] - 1]:
        assert torch.equal(lay["k_idx"][w], padded[w * P:w * P + P + 2 * span])
    # the self slot of query p is key p + span
    w = lay["Wn"] // 2
    assert torch.equal(lay["k_idx"][w, span:span + P], lay["q_idx"][w])


def _reference(g, x, lv):
    """Per-query loop over the window candidates (same parameters), for small inputs."""
    from pcc.models.context.gfa_window import POS_DIM, _bucket3, _slog, _wrap

    lay = g.layout(lv)
    kq = g.quota(x, lv, lay)
    N, C, H = x.shape[0], g.C, g.H
    d = C // H
    P = lay["P"]
    h = g.norm1(x)
    scale = torch.exp(torch.clamp(g.logit_scale, max=math.log(100.0)))
    q = F.normalize(g.q(h).view(N, H, d), dim=-1)
    kv = g.kv(h).view(N, 2, H, d)
    k, v = F.normalize(kv[:, 0], dim=-1), kv[:, 1]
    rope = g.geometry == "rope"
    if rope:
        q, k = g._rotate(q, lay["az"], lay["el"]), g._rotate(k, lay["az"], lay["el"])
    q = q * scale[None, :, None]
    if not rope:
        Tc, Ts = g.cpb_cart(g.centres), g.cpb_sph(g.centres)
    seq = torch.arange(N, device=x.device) if lay["perm"] is None else lay["perm"]
    o = torch.zeros(N, H, d, device=x.device)
    PD = POS_DIM * g.pos_moments
    pos = torch.zeros(N, H, PD, device=x.device)
    cross = torch.zeros(N, H, d, 3, device=x.device)
    for p in range(N):
        i, w, s = int(seq[p]), p // P, p % P
        slots = [l for l in range(lay["L"]) if int(lay["k_idx"][w, l]) >= 0 and int(lay["k_idx"][w, l]) != i]
        if not slots:
            continue
        js = lay["k_idx"][w, slots]
        fq, fk = lay["fq"][w, s], lay["fk"][w, slots]
        dd = fk - fq[None]
        r = lay["rq"][w, s]
        logit = (q[i][None] * k[js]).sum(-1)                                             # (n, H)
        if not rope:
            ic = _bucket3(dd[:, 0], dd[:, 1], dd[:, 2], g.per_octave, g.nmax).long()
            isp = _bucket3(dd[:, 3], _wrap(dd[:, 4]) * r, dd[:, 5] * r, g.per_octave, g.nmax).long()
            logit = logit + 16 * torch.sigmoid(Tc[ic] + Ts[isp])
        keep = torch.ones(len(slots), dtype=torch.bool, device=x.device)
        if kq is not None:
            kk = int(kq[w, s])
            keep = torch.zeros_like(keep)
            keep[torch.topk(logit.mean(1), kk).indices] = True
        a = torch.softmax(logit.masked_fill(~keep[:, None], float("-inf")), dim=0) * keep[:, None]   # (n, H)
        o[i] = (a[:, :, None] * v[js]).sum(0)
        m1 = (a[:, :, None] * fk[:, None, :]).sum(0)                                            # (H, 6)
        m = m1 - fq[None]
        m = torch.cat([m[:, :4], _wrap(m[:, 4:5]) * r, m[:, 5:6] * r], dim=1)
        feats = [m]
        if g.pos_moments == 2:   # covariance of the attended positions, per head
            p3 = fk[:, :3]
            mu = (a[:, :, None] * p3[:, None, :]).sum(0)                                        # (H, 3)
            cov = torch.einsum("nh,ni,nj->hij", a, p3, p3) - mu[:, :, None] * mu[:, None, :]
            iu = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
            feats.append(torch.stack([cov[:, i, j] for i, j in iu], dim=1))
        pos[i] = _slog(torch.cat(feats, dim=1))
        if g.cross_pos:   # which feature lies in which direction: sum_j a_j v_j (x) (p_j - p_i)
            cross[i] = _slog(torch.einsum("nh,nhd,ni->hdi", a, v[js], fk[:, :3] - fq[None, :3]))
    out = o.reshape(N, C) + g.pos_v(pos.reshape(N, H * PD))
    if g.cross_pos:
        out = out + g.cross_v(cross.reshape(N, H * d * 3))
    x = x + g.proj(out)
    return x + g.ffn(g.norm2(x))


@pytest.mark.parametrize("geometry,moments,cross", [("cpb", 1, False), ("rope", 1, False), ("rope", 2, False),
                                                   ("rope", 1, True), ("rope", 2, True)])
@pytest.mark.parametrize("order,k_mean,degree", [("morton", None, "uniform"), ("scan", None, "uniform"),
                                                 ("morton", 5, "uniform"), ("scan", 6, "feature1d"),
                                                 ("morton_shift", None, "uniform")])
def test_matches_reference(order, k_mean, degree, geometry, moments, cross):
    from pcc.graph.neighbors import morton_order
    from pcc.models.context.gfa_window import GFAWindow

    torch.manual_seed(0)
    c = torch.unique(torch.randint(0, 40, (400, 3), device="cuda"), dim=0)
    c = c[morton_order(c)].int()                                   # ELiC levels are Morton-sorted
    origin = torch.tensor([-15.0, 20.0, 20.0], device="cuda")       # all azimuths in (-pi/2, pi/2): no wrap
    lv = FakeLevel(c, origin)
    g = GFAWindow(32, order=order, window=16, span=8, k_mean=k_mean, degree=degree, geometry=geometry,
                  pos_moments=moments, cross_pos=cross, use_checkpoint=False).cuda().eval()
    for m in (g.proj, g.ffn[-1]):   # leave the identity initialisation, so that the outputs differ from x
        torch.nn.init.normal_(m.weight, std=0.2)
    x = torch.randn(c.shape[0], 32, device="cuda")
    with torch.no_grad():
        a = g(x, lv)
        b = _reference(g, x, FakeLevel(c, origin))
    assert (a - x).abs().max() > 1e-2
    assert torch.allclose(a, b, atol=2e-4, rtol=1e-4), (a - b).abs().max()


@pytest.mark.parametrize("order,k_mean,cross", [("morton", None, False), ("scan", 32, False), ("scan", None, True)])
def test_rope_fused_matches_explicit(order, k_mean, cross):
    """The fused attention kernel and the explicit softmax give the same block output (real level)."""
    from pcc.models.context.gfa_window import GFAWindow

    lv = _finest_level()
    g = GFAWindow(32, order=order, k_mean=k_mean, geometry="rope", cross_pos=cross, use_checkpoint=False).cuda().eval()
    for m in (g.proj, g.ffn[-1]):
        torch.nn.init.normal_(m.weight, std=0.2)
    x = torch.randn(lv.coords.shape[0], 32, device="cuda")
    with torch.no_grad():
        lay = g.layout(lv)
        kq = g.quota(x, lv, lay)
        a = g._block_rope(x, lay, kq, sdpa=True)
        b = g._block_rope(x, lay, kq, sdpa=False)
    # same math, different summation order: relative error ~1e-6 (fp32)
    assert ((a - b).norm() / b.norm()).item() < 1e-5, (a - b).abs().max()


@pytest.mark.parametrize("geometry", ["cpb", "rope"])
def test_exact_topk_with_ties(geometry):
    """All logits equal (identical features, no sensor origin): exactly k keys per query, not more."""
    from pcc.graph.neighbors import morton_order
    from pcc.models.context.gfa_window import GFAWindow

    c = torch.unique(torch.randint(0, 40, (400, 3), device="cuda", generator=None), dim=0)
    c = c[morton_order(c)].int()
    lv = FakeLevel(c, None)
    g = GFAWindow(32, window=16, span=8, k_mean=5, geometry=geometry, use_checkpoint=False).cuda().eval()
    x = torch.ones(c.shape[0], 32, device="cuda")
    with torch.no_grad():
        g(x, lv)
    assert float(g.last_stats["degree_mean"]) == 5.0, g.last_stats["degree_mean"]


def test_k_modes():
    """random k in training (from k_choices), all keys at evaluation, k_eval and per-node k_override."""
    from pcc.models.context.gfa_window import GFAWindow

    lv = _finest_level()
    N = lv.coords.shape[0]
    g = GFAWindow(32, order="scan", geometry="rope", k_mode="random").cuda()
    x = torch.randn(N, 32, device="cuda")
    lay = g.layout(lv)
    g.train()
    full = lay["nkeys"] == lay["L"] - 1                        # interior windows: 127 keys (128 -> 127)
    k = g.quota(x, lv, lay)[full]
    assert set(k.unique().tolist()) == {min(c, int(lay["L"]) - 1) for c in g.k_choices}
    g.eval()
    assert g.quota(x, lv, lay) is None
    g.k_eval = 8
    assert (g.quota(x, lv, lay)[lay["qvalid"]] == 8).all()
    kn = torch.randint(0, 20, (N,), device="cuda")
    g.k_override = {lv.bitdepth: kn}
    kq = g.quota(x, lv, lay)
    assert torch.equal(kq.reshape(-1)[:N], kn[lay["perm"]])
    with torch.no_grad():
        g._block_rope(x, lay, kq)
    assert abs(float(g.last_stats["degree_mean"]) - kn.float().mean().item()) < 1e-3


def test_quota_budget():
    from pcc.models.context.gfa_window import GFAWindow

    lv = _finest_level()
    g = GFAWindow(32, order="morton", k_mean=32, degree="feature1d").cuda().eval()
    x = torch.randn(lv.coords.shape[0], 32, device="cuda")
    lay = g.layout(lv)
    k = g.quota(x, lv, lay)
    full = lay["qvalid"].all(1)
    assert (k[lay["qvalid"]] >= 1).all() and (k <= lay["nkeys"][:, None]).all()
    per_window = k[full].sum(1).float() / 64
    assert (per_window - 32).abs().max() < 1.0, per_window   # budget per window = 64 x k_mean (rounding only)
    assert k[full].float().std() > 2.0                        # the budget is spread unevenly


@pytest.mark.parametrize("geometry", ["cpb", "rope"])
def test_deterministic(geometry):
    """Encoder and decoder must compute identical probabilities: two runs (layout rebuilt) are bitwise equal."""
    from pcc.models.context.gfa_window import GFAWindow

    lv = _finest_level()
    g = GFAWindow(32, order="scan", k_mean=32, geometry=geometry).cuda().eval()
    for m in (g.proj, g.ffn[-1]):
        torch.nn.init.normal_(m.weight, std=0.2)
    x = torch.randn(lv.coords.shape[0], 32, device="cuda")
    with torch.no_grad():
        a = g(x, lv)
        lv.cache.clear()
        b = g(x, lv)
    assert torch.equal(a, b)


@pytest.mark.parametrize("ctx", [
    dict(min_bitdepth=11, sites=dict(s0=dict(name="gfa_window"), s1=dict(name="gfa_window"))),
    dict(min_bitdepth=11, sites=dict(
        s0=[dict(name="gfa_window", order="morton"), dict(name="gfa_window", order="scan")],
        s1=[dict(name="gfa_window", order="morton", k_mean=32), dict(name="gfa_window", order="scan", k_mean=32)])),
    dict(min_bitdepth=11, sites=dict(
        s0=[dict(name="gfa_window", order="morton", k_mean=32, degree="feature1d"),
            dict(name="gfa_window", order="scan", k_mean=32, degree="feature1d")],
        s1=[dict(name="gfa_window", order="morton", k_mean=32, degree="entropy"),
            dict(name="gfa_window", order="scan", k_mean=32, degree="entropy")])),
    dict(min_bitdepth=11, sites=dict(
        s0=[dict(name="gfa_window", order="morton", geometry="rope", pos_moments=2, k_mode="random"),
            dict(name="gfa_window", order="scan", geometry="rope", pos_moments=2, k_mode="random")],
        s1=[dict(name="gfa_window", order="morton", geometry="rope", pos_moments=2),
            dict(name="gfa_window", order="scan", geometry="rope", pos_moments=2)])),
    dict(min_bitdepth=11, sites=dict(
        s0=[dict(name="gfa_window", order="morton", geometry="rope", cross_pos=True),
            dict(name="gfa_window", order="scan", geometry="rope", cross_pos=True, k_mode="random")],
        s1=[dict(name="gfa_window", order="morton", geometry="rope", cross_pos=True, pos_moments=2),
            dict(name="gfa_window", order="scan", geometry="rope", cross_pos=True)])),
    dict(min_bitdepth=11, sites=dict(
        s0=[dict(name="gfa_window", order="morton", geometry="rope"),
            dict(name="gfa_window", order="scan", geometry="rope", k_mean=32, degree="feature1d")],
        s1=[dict(name="gfa_window", order="morton", geometry="rope", k_mean=32),
            dict(name="gfa_window", order="scan", geometry="rope", k_mean=32, degree="entropy")]))])
def test_identity_and_train(ctx):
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
    from pcc.models.context import GFAWindow

    mods = [m for m in ours.modules() if isinstance(m, GFAWindow)]
    assert mods and any(m.last_stats for m in mods)
    # after the updates, the residual projection of the modules that ran is no longer zero
    assert any(m.proj.weight.abs().sum() > 0 for m in mods if m.last_stats)
