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


def test_laser_keep_one_previous_scan():
    with pytest.raises(AssertionError):
        LatticeFrames([FRAME], temporal=True, scans=2, laser_keep=2)


def test_laser_keep_temporal():
    """HB-209 (2026-12-21): with a previous scan, the previous scan keeps the same lasers, the placement's cones are the
    kept lasers' (renumbered) and every placed point lands on a kept laser; laser_keep=1 is unchanged."""
    import torch
    from pcc.lattice.context import prev_placement
    from pcc.lattice.data import collate

    f = str(ROOT / "data/semantickitti/sequences/08/velodyne/000400.bin")
    prev = str(ROOT / "data/semantickitti/sequences/08/velodyne/000399.bin")
    full = LatticeFrames([f], temporal=True)[0]
    sub = LatticeFrames([f], temporal=True, laser_keep=2)[0]
    pxyz, plz = read_lattice(prev)
    assert np.array_equal(full["pp"].numpy(), pxyz)
    assert np.array_equal(sub["pp"].numpy(), pxyz[plz % 2 == 0])
    assert np.array_equal(sub["ca"].numpy()[:32], full["ca"].numpy()[0:64:2])
    assert np.array_equal(sub["cc"].numpy()[:32], full["cc"].numpy()[0:64:2])
    assert (sub["cc"].numpy()[32:] >= 1e5).all()
    with torch.no_grad():
        _, _, lpp, _, _, _ = prev_placement(collate([sub]), 16.0, dedup=True)
        _, _, lpf, _, _, _ = prev_placement(collate([full]), 16.0, dedup=True)
    assert int(lpp.max()) < 32 and int(lpf.max()) >= 32
    # the kept previous points mostly land on the kept laser they came from (renumbered)
    assert np.mean(np.bincount(lpp.numpy(), minlength=64)[32:]) == 0
