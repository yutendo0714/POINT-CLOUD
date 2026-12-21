"""2026-12-21 (the 2 Hz analysis of HB-154): nuscenes.prev_sweep(back="keyframe") walks back over the sweeps to the
previous keyframe (about 0.5 s earlier); the default (the previous sweep, 0.05 s) is unchanged, and the lattice frames
take the option through NuScenesLatticeFrames(prev_back=...)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _ts(f: str) -> int:
    return int(Path(f).name.split("__")[-1].split(".")[0])


def test_prev_back_keyframe():
    from pcc.data import nuscenes
    from pcc.lattice.data_nuscenes import NuScenesLatticeFrames

    if not (ROOT / "data/nuscenes").exists():
        pytest.skip("no nuScenes data")
    files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 500)
    f = next(x for x in files if nuscenes.prev_sweep(x)[0] is not None)
    ps, Ts = nuscenes.prev_sweep(f)
    pk, Tk = nuscenes.prev_sweep(f, "keyframe")
    assert "/sweeps/" in ps and 0.04 < (_ts(f) - _ts(ps)) / 1e6 < 0.11
    assert "/samples/" in pk and 0.35 < (_ts(f) - _ts(pk)) / 1e6 < 0.7
    assert Tk.shape == (4, 4) and not np.allclose(Tk, Ts)
    with pytest.raises(AssertionError):
        nuscenes.prev_sweep(f, "two")
    p1, _ = nuscenes.prev_sweep(f, "sweep1")
    p2, _ = nuscenes.prev_sweep(f, "sweep2")
    assert p1 == ps and (p2 is None or 0.08 < (_ts(f) - _ts(p2)) / 1e6 < 0.16)
    ds_s = NuScenesLatticeFrames([f], temporal=True)
    ds_k = NuScenesLatticeFrames([f], temporal=True, prev_back="keyframe")
    if len(ds_s) == 0:
        pytest.skip("no nuScenes sensor cache")
    a, b = ds_s[0], ds_k[0]
    pa, _, _ = nuscenes.read_scan(ps)
    pb, _, _ = nuscenes.read_scan(pk)
    assert a["pp"].shape[0] == len(pa) and b["pp"].shape[0] == len(pb)
    assert np.allclose(b["T"].numpy()[:3, 3], np.diag([1.0, -1.0, 1.0]) @ Tk[:3, 3])     # mirrored (y -> -y)


def test_prev_pose_icp():
    """2026-12-21: prev_pose="icp" - the encoder's ICP pose of the previous sweep onto this scan agrees with the ego
    poses to a few cm and a fraction of a degree, and the lattice frames take it (mirrored as the ego pose)."""
    from pcc.data import nuscenes
    from pcc.lattice.data_nuscenes import NuScenesLatticeFrames, icp_pose

    if not (ROOT / "data/nuscenes").exists():
        pytest.skip("no nuScenes data")
    files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 500)
    f = next(x for x in files if nuscenes.prev_sweep(x)[0] is not None)
    pf, T = nuscenes.prev_sweep(f)
    Ti = icp_pose(pf, f)
    assert np.linalg.norm(Ti[:3, 3] - T[:3, 3]) < 0.1
    ang = np.degrees(np.arccos(np.clip((np.trace(Ti[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)))
    assert ang < 0.5
    ds = NuScenesLatticeFrames([f], temporal=True, prev_pose="icp")
    if len(ds) == 0:
        pytest.skip("no nuScenes sensor cache")
    M = np.diag([1.0, -1.0, 1.0, 1.0])
    assert np.allclose(ds[0]["T"].numpy(), M @ Ti @ M)
