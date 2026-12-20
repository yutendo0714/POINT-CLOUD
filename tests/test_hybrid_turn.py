"""HB-200's real codec (scripts/lattice/hybrid_codec.py, HYB1): a row re-based past +pi wrapped a turn below its
neighbours (found 2026-12-20 on dev, ANA-0025 7); with the turned lasers listed in the container both sides add the turn
back. Crops of a dev scan, the top 8 lasers, lasers 4-7 kept only past ~207 deg (their re-based starts wrap)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
sys.path.insert(0, str(ROOT / "third_party" / "AnyPcc" / "src"))

SCAN = ROOT / "data/semantickitti/sequences/08/velodyne/002000.bin"


def _setup(run, lead=None):
    from pcc.lattice.data import LatticeFrames, collate
    from pcc.lattice.model import OFF_MM
    from train_lattice import load_config, load_fb_base, make_model
    from hybrid_codec import rebase_rows, subset

    ck = ROOT / "outputs/runs" / run / "ckpt_final.pt"
    if not ck.exists():
        pytest.skip("no checkpoint")
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    model.eval()
    kw = dict(kw, lat_edge=True)
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    b = collate([LatticeFrames([str(SCAN)], temporal=bool(kw.get("temporal")), h_off=float(kw.get("h_off", 0.0)))[0]])
    b = subset(b, b["laser"] < 8)
    laser = b["laser"].numpy()
    idx = [np.where(laser == k)[0] for k in range(8)]
    side_all = {k_: np.array([b[k_].numpy()[ix[0]] for ix in idx]) for k_ in ("th0", "a", "c")}
    keep = (b["laser"] < 4) | (b["u"] > 2300)
    bt = subset(b, keep)
    bt_c, side_l, turn = rebase_rows(bt, side_all)
    pv = None
    q = 32.0
    if kw.get("temporal"):
        pv = np.round((b["pp"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64)
    vin = np.round((bt["p"].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64)
    return model, kw, fb, bt, bt_c, side_l, turn, pv, vin, q


@pytest.mark.parametrize("run,lead", [("EXP-0254", None), ("EXP-0255", 6), ("EXP-0256", 6)])
def test_turned_roundtrip(run, lead):
    """The untiled, tiled and tiled inter forms (the finals' F1 / F2 / F4 dev pairs; F3 is F4's model without tiles),
    with the encoder's choices as in the final streams: the part decodes to its voxel set with the turned lasers from
    the container."""
    from pcc.lattice import codec
    from hybrid_codec import parse_turn, turn_bytes, turned

    model, kw, fb, bt, bt_c, side_l, turn, pv, vin, q = _setup(run, lead)
    assert turn == [4, 5, 6, 7]
    with turned(turn):
        s, _ = codec.encode(model, kw, bt_c, q, fb, free=True, lead=lead, side_all=side_l)
    with turned(parse_turn(turn_bytes(turn))[0]):
        vox, sd = codec.decode(model, kw, s, fb, lead=lead, prev_vox=pv)
    # the encoder's choices (free, HB-144) may move duplicates: the voxel sets, as hybrid_codec.py checks them
    ud, ui = np.unique(vox, axis=0), np.unique(vin, axis=0)
    assert vox.shape == vin.shape and ud.shape == ui.shape and (ud == ui).all()
    assert codec.FrameState.__name__ == "FrameState"          # restored


def test_turned_matches_estimate():
    """Untiled (0254): with the turn the real coder's model bits match the estimate on the part (as without a wrap);
    without it the wrapped rows lose their rows-above windows."""
    from pcc.lattice import codec
    from pcc.lattice.context import build_context
    from train_lattice import with_feedback, with_messages
    from hybrid_codec import turned

    model, kw, fb, bt, bt_c, side_l, turn, pv, vin, q = _setup("EXP-0254")
    ckw = {k_: v for k_, v in kw.items() if k_ not in ("lat_edge", "units", "hdr_table")}
    with torch.no_grad():
        est = float(model(with_messages(with_feedback(build_context(bt, q, **ckw), fb, bt, q, kw), model)).double().sum())
    real = {}
    for name, tl in (("turned", turn), ("wrapped", [])):
        with turned(tl):
            _, se = codec.encode(model, kw, bt_c, q, fb, side_all=side_l)
        real[name] = se["est_bits"]["range"] + se["est_bits"]["lateral"]
    assert abs(real["turned"] / est - 1) < 0.01, (real, est)
    assert real["wrapped"] / est - 1 > 0.02, (real, est)
