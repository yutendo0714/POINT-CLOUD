"""The octree's side information as bytes (ANA-0024, check B of the 2026-12-17 review).

Until 2026-12-18 the octree's real bitstreams (scripts/anypcc/real_cone.py) gave the model the scan's motion, cones,
relative pose and the previous scan's side state as floats and only *counted* their bytes (SIDE_BYTES = 6 x 4 + 64 x 2 x
2, + 24 for the pose). Here they are written in front of the upstream byte stream, quantised as the lattice coder's
header (pcc.lattice.codec: the cones as int16 codes with the per-frame scale exponents side_scales, the pose as 6
float32, pose_side), and the model's inputs are built from the dequantised values only - the same on both sides.

  byte 0: flags = 0x80 | valid | mask << 1 | pose << 2   (0x80: never b"L", the first byte of a lattice stream, so a
          system stream tells the two coders apart without another byte)
  valid frames only (an incomplete lattice - fewer than 64 lasers recovered - uses no prior, as before):
  byte 1: the cone codes' scale exponents ka | kc << 4
  [8 bytes: which of the 64 cones exist, if some are missing]
  motion: 6 float32 | slopes a: 64 int16 | heights c: 64 int16 | [the relative pose: 6 float32]
A valid intra frame: 282 bytes (the tables assumed 280); with the pose 306 (assumed 304).

The previous-scan prior's reference is the previous frame's reconstruction: its occupied voxels at this posQ (what
both coders give back; the octree's cue re-voxelises it at prev_q = posQ), and the previous frame's dequantised side
state (motion, cones) for the rendering cue.
"""
from __future__ import annotations

import struct

import numpy as np

from pcc.lattice.codec import Q_A, Q_C, pose_from_side, pose_side, quant_side, side_scales

OFF_MM = 131072.0
K = 64


def side_encode(sensor: dict | None, T: np.ndarray | None) -> bytes:
    """sensor: dict(m, a, c, valid) as pcc.lattice.data.sensor_for (a / c: per laser, NaN = missing); T: the relative
    pose (previous file frame -> this one) or None (no reference)."""
    if sensor is None or not sensor.get("valid", True):
        return struct.pack("<B", 0x80)
    a = np.asarray(sensor["a"], dtype=np.float64)[:K]
    c = np.asarray(sensor["c"], dtype=np.float64)[:K]
    assert np.isnan(np.asarray(sensor["a"], dtype=np.float64)[K:]).all(), "more than 64 cones"
    ok = np.isfinite(a) & np.isfinite(c)
    ka, kc = side_scales(a[ok], c[ok])
    _, qa, qc = quant_side(np.zeros(K), np.where(ok, a, 0.0), np.where(ok, c, 0.0), ka, kc)
    mask = not bool(ok.all())
    h = struct.pack("<BB", 0x80 | 1 | (int(mask) << 1) | (int(T is not None) << 2), ka | (kc << 4))
    if mask:
        h += np.packbits(ok).tobytes()
    h += np.asarray(sensor["m"], dtype=np.float32).tobytes()
    h += qa.astype("<i2").tobytes() + qc.astype("<i2").tobytes()
    if T is not None:
        h += pose_side(T)[0]
    return h


def side_decode(h: bytes) -> tuple[dict, np.ndarray | None, int]:
    """-> the dequantised side state dict(m, a, c, valid), the pose (or None) and the header length."""
    (flags,) = struct.unpack_from("<B", h, 0)
    assert flags & 0x80, "not an octree frame"
    if not flags & 1:
        return dict(valid=False), None, 1
    (sc,) = struct.unpack_from("<B", h, 1)
    off = 2
    ok = np.ones(K, dtype=bool)
    if flags & 2:
        ok = np.unpackbits(np.frombuffer(h, dtype=np.uint8, count=K // 8, offset=off))[:K].astype(bool)
        off += K // 8
    m = np.frombuffer(h, dtype=np.float32, count=6, offset=off).astype(np.float64)
    off += 24
    qa = np.frombuffer(h, dtype="<i2", count=K, offset=off).astype(np.float64)
    off += 2 * K
    qc = np.frombuffer(h, dtype="<i2", count=K, offset=off).astype(np.float64)
    off += 2 * K
    a = np.where(ok, qa * (Q_A * 2 ** (sc & 15)), np.nan)
    c = np.where(ok, qc * (Q_C * 2 ** (sc >> 4)), np.nan)
    T = None
    if flags & 4:
        T = pose_from_side(np.frombuffer(h, dtype=np.float32, count=6, offset=off))
        off += 24
    return dict(m=m, a=a, c=c, valid=True), T, off


def side_state(sensor: dict | None) -> dict:
    """A scan's side state as its own frame carries it (dequantised), for the next frame's rendering cue."""
    return side_decode(side_encode(sensor, None))[0]


def voxel_set(xyz_m: np.ndarray, posq: float) -> np.ndarray:
    """The reconstruction both coders give back at posq: occupied voxels, distinct, lexicographic order."""
    return np.unique(np.round((np.asarray(xyz_m, dtype=np.float64) * 1000.0 + OFF_MM) / posq).astype(np.int64), axis=0)


def model_sensor(side: dict, T: np.ndarray | None, ref: np.ndarray | None, prev_side: dict | None,
                 posq: float) -> dict:
    """The octree model's side information (real_cone.ConeTarget) from dequantised values and the decoded reference
    (voxels at posq) only."""
    if not side["valid"]:
        return dict(valid=False, prev=None, T=None)
    s = dict(m=side["m"], a=side["a"], c=side["c"], rot=0.0, valid=True)
    if ref is not None and T is not None and len(ref):
        ok = prev_side is not None and prev_side["valid"]
        s.update(prev=(ref.astype(np.float64) * posq - OFF_MM) / 1000.0, T=T, prev_q=float(posq),
                 prev_m=prev_side["m"] if ok else None, prev_a=prev_side["a"] if ok else None,
                 prev_c=prev_side["c"] if ok else None)
    else:
        s.update(prev=None, T=None)
    return s
