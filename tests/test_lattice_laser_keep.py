"""HB-163 (2026-12-19): a sparser sensor from the same KITTI scans (LatticeFrames(laser_keep)) - every k-th laser by
elevation, renumbered 0..64/k-1, each kept laser's points, units, start azimuth and side information unchanged, and the
same points as the G-PCC subset (scripts/eval/gpcc_predgeom.py --laser-keep, read_lattice's assignment)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.data import LatticeFrames  # noqa: E402
from pcc.lattice.sensor import read_lattice  # noqa: E402

FRAME = str(ROOT / "data/semantickitti/sequences/08/velodyne/000000.bin")


@pytest.mark.parametrize("k", [2, 4])
def test_laser_keep_subset(k):
    full = LatticeFrames([FRAME])[0]
    sub = LatticeFrames([FRAME], laser_keep=k)[0]
    lz = full["laser"].numpy()
    keep = lz % k == 0
    assert sorted(set(sub["laser"].numpy().tolist())) == list(range(64 // k))
    assert np.array_equal(sub["laser"].numpy(), lz[keep] // k)
    for key in ("p", "u", "th0", "m", "a", "c"):
        assert np.array_equal(sub[key].numpy(), full[key].numpy()[keep]), key
    xyz, laser = read_lattice(FRAME)
    assert np.array_equal(sub["p"].numpy(), xyz[laser % k == 0])


def test_laser_keep_intra_only():
    with pytest.raises(AssertionError):
        LatticeFrames([FRAME], temporal=True, laser_keep=2)
