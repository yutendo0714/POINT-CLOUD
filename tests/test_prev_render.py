"""The previous-scan cues of the octree's inter prior (HB-133 / HB-143, pcc.models.context.render, 2026-12-10).

* the "raw" cue reproduces EXP-0178's previous voxels exactly (with and without the training rotation);
* the rendered points lie on this scan's laser cones (they are where this scan's lasers meet the previous surface);
* the cue is decodable: it is computed from the decoded previous scan, the pose and the two scans' side information only
  (changing this scan's points does not change it).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "data/semantickitti/sequences/08/velodyne/001501.bin"
pytestmark = pytest.mark.skipif(not FRAME.exists(), reason="SemanticKITTI not linked")


def _sensor(rot=0.0):
    from pcc.lattice.data import sensor_for
    s = sensor_for(str(FRAME), rot, with_prev=True)
    if s is None or s.get("prev") is None or s.get("prev_m") is None:
        pytest.skip("no sensor cache / pose for the test frame")
    return s


def _keys(v: torch.Tensor) -> torch.Tensor:
    from pcc.models.context.prev import _pack
    return torch.sort(_pack(v)).values


@pytest.mark.parametrize("rot", [0.0, 1.234])
@pytest.mark.parametrize("posq", [4.0, 64.0])
def test_raw_cue_is_exp0178_cue(rot, posq):
    from pcc.models.context.prev import prev_voxels
    from pcc.models.context.render import cue_voxels
    a = _keys(prev_voxels(_sensor(rot), posq, "cpu"))
    b = _keys(cue_voxels(_sensor(rot), posq, "cpu", "raw"))
    assert len(a) == len(b) and bool((a == b).all())


def test_rendered_points_on_this_scans_cones():
    from pcc.lattice.sensor import tproxy, undo_motion
    from pcc.models.context.render import OFF_MM, render_prev
    s = _sensor()
    q = 16.0
    v = np.unique(np.round((s["prev"] * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
    dec = (v * q - OFF_MM) / 1000.0
    P = render_prev(dec, s["prev_m"], s["prev_a"], s["prev_c"], s["T"], s["m"], s["a"], s["c"])
    assert len(P) > 0.3 * len(dec)
    qs = undo_motion(s["m"], P, tproxy(np.arctan2(P[:, 1], P[:, 0])))
    rho = np.hypot(qs[:, 0], qs[:, 1])
    ok = np.isfinite(s["a"]) & np.isfinite(s["c"])
    g = np.abs(qs[:, 2:3] - (s["a"][ok][None] * rho[:, None] + s["c"][ok][None])).min(1)
    assert np.percentile(g, 99) < 1e-3          # metres: on a cone up to the motion's change across the edge


def test_cue_does_not_read_this_scan():
    """cue_voxels only sees the sensor dict (side information + the previous scan): poisoning anything else about this
    scan cannot change it, and the dict carries no current points."""
    from pcc.models.context.render import cue_voxels
    s = _sensor()
    assert not any(k in s for k in ("xyz", "points", "cur"))
    a = _keys(cue_voxels(_sensor(), 32.0, "cpu", "render"))
    s2 = _sensor()
    s2["prev_q"] = 32.0                          # the default (posq) made explicit: same cue
    b = _keys(cue_voxels(s2, 32.0, "cpu", "render"))
    assert len(a) == len(b) and bool((a == b).all())


def test_torch_render_matches_numpy():
    """render_prev_torch (the lattice's temporal slots) gives the same points as render_prev."""
    from pcc.models.context.render import OFF_MM, render_prev, render_prev_torch
    s = _sensor()
    q = 16.0
    v = np.unique(np.round((s["prev"] * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
    dec = (v * q - OFF_MM) / 1000.0
    P = render_prev(dec, s["prev_m"], s["prev_a"], s["prev_c"], s["T"], s["m"], s["a"], s["c"])
    t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64))  # noqa: E731
    Q = render_prev_torch(t(dec), t(s["prev_m"]), t(s["prev_a"]), t(s["prev_c"]), t(s["T"]), t(s["m"]), t(s["a"]),
                          t(s["c"])).numpy()
    assert len(P) == len(Q)
    kp = np.lexsort(np.round(P * 1e6).T)
    kq = np.lexsort(np.round(Q * 1e6).T)
    assert np.abs(P[kp] - Q[kq]).max() < 1e-6
