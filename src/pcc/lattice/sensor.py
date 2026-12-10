"""KITTI (HDL-64E) acquisition lattice recovered from the native point order.

KITTI stores each scan laser by laser (decreasing elevation); each laser as one sweep that **starts and ends at
the forward direction** (azimuth 0), not at +-180 deg. A new laser therefore starts where the azimuth, taken in
[0, 2 pi), jumps back by more than half a turn. (Splitting at the +-180 deg wrap, as `pcc.data.rings` and
ANA-0008 / ANA-0009 did, gives 65 segments that each join the back half of laser k with the front half of laser
k + 1 - found 2026-12-07, ANA-0010.)

The scans are motion-compensated with a time proxy that wraps at 180 deg (behind the car): a 6-parameter rigid
motion linear in t = (azimuth - 180 deg) mod 360 / 360 - 0.5 plus a cone per laser explains the elevation of every
point to 0.02 mrad (ANA-0010, `scripts/analysis/ray_model.py`).
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi


def azimuth_2pi(xyz: np.ndarray) -> np.ndarray:
    return np.mod(np.arctan2(xyz[:, 1], xyz[:, 0]), TWO_PI)


def lasers_from_order(xyz: np.ndarray) -> np.ndarray:
    """Laser index (0 = top) per point of a KITTI scan in its native order."""
    th = azimuth_2pi(xyz)
    starts = np.r_[0, np.where(np.diff(th) < -np.pi)[0] + 1]
    return np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(xyz)]))


def read_lattice(path: str) -> tuple[np.ndarray, np.ndarray]:
    """xyz (float64) and laser index of one KITTI scan, in the native order (= firing order within each laser).

    Do not re-sort by the file azimuth: the motion compensation shifts near points by up to ~0.4 m / r in azimuth,
    so at depth edges the file azimuth order is not the firing order (the decoder follows the firing order)."""
    xyz = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    return xyz, lasers_from_order(xyz)


# --- KITTI motion compensation + per-laser cones (ANA-0010) -------------------------------------------------------

def tproxy(phi_file: np.ndarray) -> np.ndarray:
    """KITTI's time proxy of the motion compensation: linear in the file azimuth, cut at 180 deg, in [-0.5, 0.5)."""
    return np.mod(phi_file - np.pi, TWO_PI) / TWO_PI - 0.5


def _rotvec_apply(rv: np.ndarray, v: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Rodrigues rotation of rows v by rotation vectors rv (rows)."""
    th = np.linalg.norm(rv, axis=1, keepdims=True)
    k = np.divide(rv, th, out=np.zeros_like(rv), where=th > 0)
    if inverse:
        k = -k
    c, s = np.cos(th), np.sin(th)
    return v * c + np.cross(k, v) * s + k * (k * v).sum(1, keepdims=True) * (1 - c)


def undo_motion(m: np.ndarray, p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Sensor-frame points from file-frame points: p_file = R(t w) p_s + t v  ->  p_s = R(t w)^T (p_file - t v)."""
    return _rotvec_apply(np.outer(t, m[3:6]), p - np.outer(t, m[0:3]), inverse=True)


def redo_motion(m: np.ndarray, q: np.ndarray, t: np.ndarray) -> np.ndarray:
    return _rotvec_apply(np.outer(t, m[3:6]), q) + np.outer(t, m[0:3])


def cone_fit(rho: np.ndarray, z: np.ndarray, laser: np.ndarray, K: int, w: np.ndarray | None = None):
    """Weighted least squares z = a_k rho + c_k per laser (closed form)."""
    w = np.ones_like(rho) if w is None else w
    S = np.bincount(laser, w, K) + 1e-12
    Sr, Sz = np.bincount(laser, w * rho, K), np.bincount(laser, w * z, K)
    Srr, Srz = np.bincount(laser, w * rho * rho, K), np.bincount(laser, w * rho * z, K)
    det = S * Srr - Sr * Sr + 1e-12
    return (S * Srz - Sr * Sz) / det, (Srr * Sz - Sr * Srz) / det


def cone_residual(q: np.ndarray, laser: np.ndarray, a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angular distance (rad, approx.) of sensor-frame points from their laser's cone."""
    rho = np.hypot(q[:, 0], q[:, 1])
    ak = a[laser]
    return (q[:, 2] - ak * rho - c[laser]) / np.sqrt(1 + ak * ak) / np.linalg.norm(q, axis=1)


def fit_sensor(p: np.ndarray, laser: np.ndarray, sub: int = 12, K: int | None = None):
    """Motion m = (vx, vy, vz, wx, wy, 0) per frame and cones (a, c) per laser, by variable projection
    (yaw does not change elevations and is left at 0). Returns m (6,), a (K,), c (K,)."""
    from scipy.optimize import least_squares

    K = int(laser.max()) + 1 if K is None else K
    ps, ls = p[::sub], laser[::sub]
    t = tproxy(np.arctan2(ps[:, 1], ps[:, 0]))

    def fun(m5):
        q = undo_motion(np.r_[m5, 0.0], ps, t)
        a, c = cone_fit(np.hypot(q[:, 0], q[:, 1]), q[:, 2], ls, K)
        return cone_residual(q, ls, a, c)

    r = least_squares(fun, np.zeros(5), loss="soft_l1", f_scale=2e-4, x_scale=0.1, diff_step=1e-6, max_nfev=200)
    m = np.r_[r.x, 0.0]
    q = undo_motion(m, ps, t)
    rho = np.hypot(q[:, 0], q[:, 1])
    a, c = cone_fit(rho, q[:, 2], ls, K)
    for _ in range(3):                                   # robust refit of the cones (IRLS, Huber at 0.1 mrad)
        res = np.abs(cone_residual(q, ls, a, c))
        a, c = cone_fit(rho, q[:, 2], ls, K, w=np.minimum(1.0, 1e-4 / np.maximum(res, 1e-12)))
    return m, a, c


def fit_sensor_times(p: np.ndarray, laser: np.ndarray, t: np.ndarray, K: int, sub: int = 3):
    """fit_sensor with explicit per-point times t (fractions of the sweep; nuScenes, ADR-0016: from the firing index,
    reference at the sweep end, t = firing / n_firings - 1 in [-1, 0)). Returns m (6,), a (K,), c (K,) with
    p_file = R(t w) p_sensor + t v (yaw rate left at 0, as fit_sensor)."""
    from scipy.optimize import least_squares

    ps, ls, ts = p[::sub], laser[::sub], t[::sub]

    def fun(m5):
        q = undo_motion(np.r_[m5, 0.0], ps, ts)
        a, c = cone_fit(np.hypot(q[:, 0], q[:, 1]), q[:, 2], ls, K)
        return cone_residual(q, ls, a, c)

    r = least_squares(fun, np.zeros(5), loss="soft_l1", f_scale=2e-4, x_scale=0.1, diff_step=1e-6, max_nfev=200)
    m = np.r_[r.x, 0.0]
    q = undo_motion(m, p, t)
    rho = np.hypot(q[:, 0], q[:, 1])
    a, c = cone_fit(rho, q[:, 2], laser, K)
    for _ in range(3):                                   # robust refit of the cones (IRLS, Huber at 0.1 mrad)
        res = np.abs(cone_residual(q, laser, a, c))
        a, c = cone_fit(rho, q[:, 2], laser, K, w=np.minimum(1.0, 1e-4 / np.maximum(res, 1e-12)))
    return m, a, c
