"""First pass of HB-143 on the lattice (2026-12-10): would the rendered previous scan be a better temporal anchor than
the raw previous points where the intra prediction fails?

The inter lattice (EXP-0159 / 0177) gives each return slots from the previous scan: the decoded previous points moved
by the pose, assigned to this scan's lasers by the nearest cone, nearest in azimuth. The rendered points
(pcc.models.context.render) lie on this scan's cones where its lasers meet the previous surface. Here, per return of
this scan (dev frames, ground-truth poses, previous scan decoded at posQ 4):
  intra   = the median of the previous firing's range and the laser above's range at this azimuth (LOCO-like)
  raw     = the horizontal range of the nearest raw previous point of this laser (by nearest cone), |d az| < 0.2 deg
  render  = the same for the rendered points of this laser
Errors |predicted - true| of the horizontal range, overall and where the intra error is large (> 0.3 m: edges,
returns after gaps - where the temporal slots carry the bits).

  nice -n 19 python scripts/analysis/temporal_render_firstpass.py --n 10
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pcc.lattice.context import UNIT
from pcc.lattice.data import sensor_for
from pcc.lattice.sensor import read_lattice, tproxy, undo_motion
from pcc.models.context.render import OFF_MM, render_prev

REPO = Path(__file__).resolve().parents[2]


def to_sensor(s, p):
    q = undo_motion(s["m"], p, tproxy(np.arctan2(p[:, 1], p[:, 0])))
    rho = np.hypot(q[:, 0], q[:, 1])
    g = q[:, 2:3] - (s["a"][None] * rho[:, None] + s["c"][None])
    g = np.where(np.isfinite(g), np.abs(g), np.inf)
    return np.arctan2(q[:, 1], q[:, 0]), rho, g.argmin(1)


def nearest(az_src, rho_src, k_src, az_q, k_q, tol=np.radians(0.2)):
    """Range of the nearest source point of the same laser within tol in azimuth (nan if none)."""
    out = np.full(len(az_q), np.nan)
    for k in np.unique(k_q):
        ms, mq = k_src == k, np.where(k_q == k)[0]
        if ms.sum() < 2:
            continue
        o = np.argsort(az_src[ms])
        a, r = az_src[ms][o], rho_src[ms][o]
        j = np.searchsorted(a, az_q[mq]).clip(1, len(a) - 1)
        jj = np.where(np.abs(a[j] - az_q[mq]) < np.abs(a[j - 1] - az_q[mq]), j, j - 1)
        ok = np.abs(a[jj] - az_q[mq]) < tol
        out[mq[ok]] = r[jj[ok]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, default=4.0)
    args = ap.parse_args()
    files = sorted((REPO / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))[
        args.stride // 2:: args.stride][: args.n]
    E = {k: [] for k in ("intra", "raw", "render")}
    for f in files:
        s = sensor_for(str(f), with_prev=True)
        if s is None or s.get("prev") is None or s.get("prev_m") is None:
            continue
        xyz, laser = read_lattice(str(f))
        az, rho, kc = to_sensor(s, xyz)
        # intra: previous firing of the same laser, and the laser above at the nearest azimuth
        prev_r = np.full(len(xyz), np.nan)
        same = np.r_[False, laser[1:] == laser[:-1]]
        prev_r[same] = rho[:-1][same[1:]]
        up_r = np.full(len(xyz), np.nan)
        for k in np.unique(laser):
            mq = np.where(laser == k)[0]
            mu = np.where(laser == k - 1)[0]
            if len(mu) < 2:
                continue
            o = np.argsort(az[mu])
            a, r = az[mu][o], rho[mu][o]
            j = np.searchsorted(a, az[mq]).clip(1, len(a) - 1)
            jj = np.where(np.abs(a[j] - az[mq]) < np.abs(a[j - 1] - az[mq]), j, j - 1)
            ok = np.abs(a[jj] - az[mq]) < 3 * UNIT
            up_r[mq[ok]] = r[jj[ok]]
        intra = np.where(np.isnan(up_r), prev_r, np.where(np.isnan(prev_r), up_r, 0.5 * (prev_r + up_r)))
        # previous scan decoded at posQ
        q = args.posq
        v = np.unique(np.round((s["prev"] * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
        dec = (v * q - OFF_MM) / 1000.0
        x_raw = dec @ s["T"][:3, :3].T + s["T"][:3, 3]
        x_ren = render_prev(dec, s["prev_m"], s["prev_a"], s["prev_c"], s["T"], s["m"], s["a"], s["c"])
        a_r, r_r, k_r = to_sensor(s, x_raw)
        a_n, r_n, k_n = to_sensor(s, x_ren)
        raw = nearest(a_r, r_r, k_r, az, kc)
        ren = nearest(a_n, r_n, k_n, az, kc)
        E["intra"].append(np.abs(intra - rho))
        E["raw"].append(np.abs(raw - rho))
        E["render"].append(np.abs(ren - rho))
    e = {k: np.concatenate(v) for k, v in E.items()}
    bad = e["intra"] > 0.3
    print(f"{len(e['intra'])} returns; intra error > 0.3 m on {100 * np.nanmean(bad):.1f}%")
    for name in ("intra", "raw", "render"):
        x = e[name]
        cov = np.isfinite(x).mean()
        xb = x[bad & np.isfinite(x)]
        print(f"{name:7s}: coverage {cov:.2f}, median |err| {1000 * np.nanmedian(x):.0f} mm, < 5 cm {np.nanmean(x < 0.05):.2f}; "
              f"where intra > 0.3 m: coverage {np.isfinite(x[bad]).mean():.2f}, median {1000 * np.median(xb):.0f} mm, "
              f"< 5 cm {np.mean(xb < 0.05):.2f}, < 15 cm {np.mean(xb < 0.15):.2f}")


if __name__ == "__main__":
    main()
