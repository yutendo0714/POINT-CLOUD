"""HB-212 (2026-12-21): with PCC_POSES=est (train_lattice: data.poses: est) the KITTI relative pose is the encoder's ICP
estimate from outputs/cache/est_relpose (as on the test sequences), close to but not equal to the ground truth."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_rel_pose_est(monkeypatch):
    from pcc.lattice import data

    f = str(ROOT / "data/semantickitti/sequences/08/velodyne/000400.bin")
    if not (ROOT / "outputs/cache/est_relpose/08.npz").exists():
        pytest.skip("no ICP cache for 08")
    monkeypatch.delenv("PCC_POSES", raising=False)
    G = np.asarray(data.rel_pose(f))
    monkeypatch.setenv("PCC_POSES", "est")
    E = np.asarray(data.rel_pose(f))
    assert E.shape == (4, 4) and not np.allclose(E, G)
    assert np.linalg.norm(E[:3, 3] - G[:3, 3]) < 0.2
    d = data.LatticeFrames([f], temporal=True)[0]
    assert np.allclose(d["T"].numpy(), E)
