"""HB-189 (2026-12-19): bottom-first decoding (LatticeFrames(laser_flip)) - the lasers renumbered (L - 1) - laser and
the points reordered by the new number with each laser's firing order kept; the same points, units and side information
per point; intra only."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.data import LatticeFrames  # noqa: E402

FRAME = str(ROOT / "data/semantickitti/sequences/08/velodyne/000000.bin")


@pytest.mark.parametrize("keep", [1, 2])
def test_laser_flip(keep):
    full = LatticeFrames([FRAME], laser_keep=keep)[0]
    fl = LatticeFrames([FRAME], laser_keep=keep, laser_flip=True)[0]
    L = 64 // keep
    lz, lf = full["laser"].numpy(), fl["laser"].numpy()
    assert np.all(np.diff(lf) >= 0)                                    # sorted by the new number
    for k in range(L):
        a_, b_ = np.where(lz == k)[0], np.where(lf == L - 1 - k)[0]
        assert len(a_) == len(b_)
        for key in ("p", "u", "th0", "m", "a", "c"):                  # the same laser's points, in firing order
            assert np.array_equal(fl[key].numpy()[b_], full[key].numpy()[a_]), (k, key)


def test_laser_flip_intra_only():
    with pytest.raises(AssertionError):
        LatticeFrames([FRAME], temporal=True, laser_flip=True)
