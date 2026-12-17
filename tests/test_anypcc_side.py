"""The octree's side information as bytes (pcc.anypcc.side, ANA-0024 check B, 2026-12-18)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

F = ROOT / "data/semantickitti/sequences/08/velodyne/001001.bin"


@pytest.mark.skipif(not F.exists(), reason="SemanticKITTI not available")
def test_side_roundtrip():
    """Written and read back: the dequantised cones within half a step of the floats (the lattice header's codes),
    NaN where a cone is missing (mask byte only then), the pose as pose_side; the first byte never b"L"; the header
    length self-delimiting; a frame without a complete lattice carries one byte and no prior."""
    from pcc.anypcc import side
    from pcc.lattice.codec import Q_A, Q_C
    from pcc.lattice.data import rel_pose, sensor_for

    s = sensor_for(str(F), 0.0)
    T = rel_pose(str(F))
    for TT, n in ((None, 282), (T, 306)):
        h = side.side_encode(s, TT)
        assert len(h) == n and h[0] & 0x80 and h[:1] != b"L"
        d, Tq, hl = side.side_decode(h + b"payload")
        assert hl == n and d["valid"] and (Tq is None) == (TT is None)
        assert np.nanmax(np.abs(d["a"] - s["a"][:64])) <= Q_A / 2 + 1e-12
        assert np.nanmax(np.abs(d["c"] - s["c"][:64])) <= Q_C / 2 + 1e-12
        if TT is not None:
            assert np.abs(Tq - T).max() < 1e-6
    s2 = dict(s, a=s["a"].copy())
    s2["a"][7] = np.nan
    d2, _, hl2 = side.side_decode(side.side_encode(s2, None))
    assert hl2 == 290 and np.isnan(d2["a"][7]) and np.isnan(d2["c"][7]) and np.isfinite(d2["a"][6])
    d3, T3, hl3 = side.side_decode(side.side_encode(dict(s, valid=False), T))
    assert hl3 == 1 and not d3["valid"] and T3 is None
    assert side.model_sensor(d3, None, None, None, 16.0) == dict(valid=False, prev=None, T=None)


@pytest.mark.skipif(not F.exists(), reason="SemanticKITTI not available")
def test_model_sensor_reference():
    """The reference enters as the previous frame's voxel centres at this posQ: re-voxelised at prev_q = posQ (as the
    octree's cue does) they give back the same voxel set; the previous side state passes the rendering cue's inputs."""
    from pcc.anypcc import side
    from pcc.lattice.data import rel_pose, sensor_for

    prev = ROOT / "data/semantickitti/sequences/08/velodyne/001000.bin"
    xyz = np.fromfile(prev, dtype=np.float32).reshape(-1, 4)[:, :3]
    ref = side.voxel_set(xyz, 32.0)
    d, Tq, _ = side.side_decode(side.side_encode(sensor_for(str(F), 0.0), rel_pose(str(F))))
    ps = side.side_state(sensor_for(str(prev), 0.0))
    ms = side.model_sensor(d, Tq, ref, ps, 32.0)
    back = side.voxel_set(ms["prev"], ms["prev_q"])
    assert back.shape == ref.shape and (back == ref).all()
    assert ms["prev_m"] is ps["m"] and ms["prev_a"] is ps["a"] and ms["T"] is Tq
