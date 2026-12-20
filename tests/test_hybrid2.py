"""HB-205 + HB-206 (2026-12-20): the hybrid's second form (pcc.lattice.hybrid2) - the steps over the lattice units and
the phase anchors decode exactly what they encoded."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))

SCAN = ROOT / "data/semantickitti/sequences/08/velodyne/002000.bin"


def _rows(b, keep=None):
    from pcc.lattice import codec
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    sel = np.ones(len(laser), bool) if keep is None else keep
    idx = [np.where((laser == k) & sel)[0] for k in range(K)]
    u_list = [b["u"].numpy()[ix].astype(np.int64) for ix in idx]
    th0 = np.array([b["th0"].numpy()[np.where(laser == k)[0][0]] for k in range(K)])
    codes = codec.quant_side(th0, th0 * 0, th0 * 0)[0]
    return u_list, [len(ix) for ix in idx], codes


def test_steps_without_octree_units_identical():
    """With no octree unit (sk None) the steps write the bytes of codec.code_steps_py / code_steps_xl_py, and the
    length-only pass gives the coder's bits."""
    from pcc.lattice import codec, hybrid2
    from pcc.lattice.data import LatticeFrames, collate

    b = collate([LatticeFrames([str(SCAN)])[0]])
    u_list, counts, codes = _rows(b)
    a0 = codec.start_units(codes)
    for lat3, ref in ((False, lambda cd: codec.code_steps_py(cd, u_list, counts)),
                      (True, lambda cd: codec.code_steps_xl_py(cd, u_list, counts, a0))):
        e1, e2 = codec.Enc(), codec.Enc()
        hybrid2.code_steps_skip(e1, u_list, counts, a0, None, lat3)
        ref(e2)
        assert e1.finish() == e2.finish()
        L = hybrid2.code_steps_skip(None, u_list, counts, a0, None, lat3)
        assert abs(L - e2.bits["steps"]) < 1e-6 * L


def test_skipmap_lasers_without_octree_units():
    """Lasers below every split (lattice everywhere) and lasers in the octree everywhere."""
    from pcc.lattice import hybrid2
    sk = hybrid2.SkipMap(np.zeros(3), [2] * 8 + [0] * 8, 16, umax=4200)   # rows start at 0 rad: 0..180 deg octree
    assert sk.pos[0][0] == 2000 and sk.pos[0][-1] == 3999 and sk.left(0, 2000) == 1999
    assert len(sk.pos[2]) == 0                                                # laser 2: octree everywhere
    sk = hybrid2.SkipMap(np.zeros(2), [64] * 16, 16, umax=4200)              # lattice everywhere
    assert sk.lat[0].all() and sk.left(0, 10) == 4201 - 11 and sk.left(1, 4199) == 1


def test_steps_skip_roundtrip():
    """A per-sector split (the nominal sectors): the steps over the lattice units decode to the units, the rows'
    first units through code_u0; the restarts' long steps get cheap."""
    from pcc.lattice import codec, hybrid2
    from pcc.lattice.data import LatticeFrames, collate

    b = collate([LatticeFrames([str(SCAN)])[0]])
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    _, _, codes = _rows(b)
    th0d = codes.astype(np.float64) * codec.Q_TH0
    rng = np.random.default_rng(0)
    Ls = rng.choice(hybrid2.SPLITS, 16)
    keep = laser < Ls[hybrid2.nominal_sector(th0d[laser] + codec.UNIT * b["u"].numpy(), 16)]
    u_list, counts, _ = _rows(b, keep)
    sk = hybrid2.SkipMap(th0d, Ls, 16)
    a0 = codec.start_units(codes)
    for lat3 in (False, True):
        for E in (-1, hybrid2.E_LEFT):
            e = codec.Enc()
            u0 = [int(u[0]) if len(u) else 0 for u in u_list]
            hybrid2.code_u0(e, sk, counts, u0)
            hybrid2.code_steps_skip(e, u_list, counts, a0, sk, lat3, E=E)
            d = codec.Dec(e.finish())
            u0d = hybrid2.code_u0(d, sk, counts, None)
            back = hybrid2.code_steps_skip(d, None, counts, a0, sk, lat3, u0s=u0d, E=E)
            assert all(np.array_equal(x, y) for x, y in zip(u_list, back))
            e0 = codec.Enc()                     # the first units' bits alone (code_u0 counts as "steps" too)
            hybrid2.code_u0(e0, sk, counts, u0)
            L = hybrid2.code_steps_skip(None, u_list, counts, a0, sk, lat3, E=E)
            assert abs(L + e0.bits.get("steps", 0.0) - e.bits["steps"]) < 1e-6 * L
        with_skip = hybrid2.code_steps_skip(None, u_list, counts, a0, sk, lat3)
        plain = hybrid2.code_steps_skip(None, u_list, counts, a0, None, lat3)
        assert with_skip < plain


@pytest.mark.parametrize("D", [1e-3, None])
def test_roundtrip_part(D):
    """The lattice part of a crop (top 8 lasers, the first ~1,400 units) with octree sectors in the middle: every
    kept return decodes to its voxel in order; with D the restarts send their phases."""
    from pcc.lattice import codec, hybrid2
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, load_fb_base, make_model

    run = "EXP-0254"
    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    kw = dict(kw, lat_edge=True)
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    b = collate([LatticeFrames([str(SCAN)], h_off=float(kw.get("h_off", 0.0)))[0]])
    keep = (b["laser"] < 8) & (b["u"] < 1400)
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    laser = b["laser"].numpy()
    idx = [np.where(laser == k)[0] for k in range(8)]
    side_all = {k_: np.array([b[k_].numpy()[ix[0]] for ix in idx]) for k_ in ("th0", "a", "c")}
    Ls = [8] * 16
    for s_ in range(16):                       # every other sector: lasers >= 3 to the octree
        if s_ % 2:
            Ls[s_] = 3 if s_ % 4 == 1 else 0
    posq = 32.0
    stream, kp, st = hybrid2.encode_part(model, kw, b, posq, side_all, 16, Ls, fb, D=D)
    assert 0 < kp.sum() < len(kp)
    vox, sd = hybrid2.decode_part(model, kw, stream, 16, Ls, fb, D=D)
    pk = b["p"].numpy()[kp]
    lk = laser[kp]
    order = np.argsort(lk, kind="stable")
    vin = np.round((pk[order] * 1000.0 + OFF_MM) / posq).astype(np.int64)
    assert vox.shape == vin.shape and (vox == vin).all()
    if D:
        assert st["restarts"] > 0 and sd["anchors"] == st["anchors"]
    Lc = [hybrid2.SPLITS[i % len(hybrid2.SPLITS)] for i in range(16)]       # the container's codes (SPLITS values)
    whole = hybrid2.pack(16, Lc, 1 if D else 0, stream, b"oct")
    n_sec, Ls2, fl, s_lat, s_oct = hybrid2.unpack(whole)
    assert n_sec == 16 and list(Ls2) == Lc and fl == (1 if D else 0) and s_lat == stream and s_oct == b"oct"


@pytest.mark.parametrize("tiles,D", [(True, None), (False, 1e-3), (True, 1e-3)])
def test_roundtrip_part_inter(tiles, D):
    """Inter (EXP-0256's model, the previous scan and the relative pose): with its tiles (lead 6, the encoder's choices)
    and without them, with and without the anchors (with tiles their spans stay in their chains): the part decodes to
    its voxel set."""
    from pcc.lattice import hybrid2
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, load_fb_base, make_model
    from hybrid_codec import subset

    run = "EXP-0256"
    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    kw = dict(kw, lat_edge=True)
    lead = 6
    if not tiles:
        kw = {k_: v for k_, v in kw.items() if k_ not in ("sectors", "bands", "stagger")}
        lead = None
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    b = collate([LatticeFrames([str(SCAN)], temporal=True, h_off=float(kw.get("h_off", 0.0)))[0]])
    b = subset(b, (b["laser"] < 8) & (b["u"] < 1400))
    laser = b["laser"].numpy()
    idx = [np.where(laser == k)[0] for k in range(8)]
    side_all = {k_: np.array([b[k_].numpy()[ix[0]] for ix in idx]) for k_ in ("th0", "a", "c")}
    Ls = [8 if s_ % 2 == 0 else (3 if s_ % 4 == 1 else 0) for s_ in range(16)]
    posq = 32.0
    stream, kp, st = hybrid2.encode_part(model, kw, b, posq, side_all, 16, Ls, fb, D=D, lead=lead, free=tiles)
    pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / posq).astype(np.int64)
    vox, sd = hybrid2.decode_part(model, kw, stream, 16, Ls, fb, D=D, lead=lead, prev_vox=pv)
    vin = np.round((b["p"].numpy()[kp] * 1000.0 + OFF_MM) / posq).astype(np.int64)
    ud, ui = np.unique(vox, axis=0), np.unique(vin, axis=0)
    assert vox.shape == vin.shape and ud.shape == ui.shape and (ud == ui).all()
    if D:
        # with tiles (8 sectors of 45 deg) a lattice part that stops at a 22.5-deg octree sector resumes in the next
        # tile: the restart is a chain head (nominal azimuth, as the tiled codec) - no anchors in this crop
        assert (st["restarts"] == 0) if tiles else (st["restarts"] > 0)
        assert sd["anchors"] == st["anchors"]
