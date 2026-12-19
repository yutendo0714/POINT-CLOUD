"""HB-198 first look (2026-12-19): the high-frequency part of the nuScenes azimuth residual (per laser, after a line in
the firing index and a 33-firing median) and how much of it is common to the lasers of one firing (the HDL-32E reports
one 0.01-deg azimuth per firing block). CPU, 8 val frames."""
import sys, numpy as np
from pathlib import Path
ROOT = Path("/workspace/POINT-CLOUD"); sys.path.insert(0, str(ROOT / "src"))
from pcc.data import nuscenes
from pcc.lattice.sensor import undo_motion
from pcc.lattice import data_nuscenes as dn
from scipy.ndimage import median_filter
files = [f for f in nuscenes.split_files(ROOT / "data/nuscenes", "val", stride=1) if nuscenes.sensor_for(f) is not None]
pick = files[::max(1, len(files)//8)][:8]
C1, C2, Cg, HF = [], [], [], []
for f in pick:
    xyz, ring, firing = nuscenes.read_scan(f); nf = nuscenes.firings_per_ring(f)
    xyz = xyz.copy(); xyz[:, 1] = -xyz[:, 1]
    laser = (dn.N_RINGS - 1 - ring).astype(np.int64)
    m, _, _ = dn.mirrored_sensor(f)
    q = undo_motion(m, xyz, firing / nf - 1.0)
    rho = np.hypot(q[:, 0], q[:, 1]); th = np.arctan2(q[:, 1], q[:, 0])
    K = dn.N_RINGS
    R = np.full((K, nf + 2), np.nan)     # residual per laser per firing, high-frequency part
    for k in range(K):
        s = np.where((laser == k) & (rho > 3) & (rho < 60))[0]
        if len(s) < 300: continue
        s = s[np.argsort(firing[s])]
        t = np.unwrap(th[s]); fi = firing[s].astype(int)
        A = np.stack([np.ones(len(s)), fi.astype(float)], 1)
        coef, *_ = np.linalg.lstsq(A, t, rcond=None)
        r = t - A @ coef
        hf = r - median_filter(r, size=33, mode="nearest")      # the part a smooth per-laser tracker would miss
        ok = np.abs(hf) < 0.01
        R[k, fi[ok]] = hf[ok]
    HF.append(np.nanstd(R))
    for k in range(K - 1):
        a, b = R[k], R[k + 1]; ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 200: C1.append(np.corrcoef(a[ok], b[ok])[0, 1])
    for k in range(K - 2):
        a, b = R[k], R[k + 2]; ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 200: C2.append(np.corrcoef(a[ok], b[ok])[0, 1])
    # the common part per firing: median over lasers; fraction of variance it explains
    cm = np.nanmedian(R, 0)
    ok = np.isfinite(R) & np.isfinite(cm)[None, :]
    v0 = np.nanvar(R[ok]); v1 = np.nanvar((R - cm[None, :])[ok])
    Cg.append(1 - v1 / v0)
print(f"{len(pick)} nuScenes val frames: high-frequency azimuth residual std {1000*np.mean(HF):.3f} mrad")
print(f"corr(laser k, k+1) at the same firing: median {np.median(C1):.3f}; (k, k+2): {np.median(C2):.3f}")
print(f"variance explained by the per-firing median over lasers: {np.mean(Cg):.3f} (includes the laser's own share 1/32)")
