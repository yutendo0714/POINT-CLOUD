"""Bjontegaard delta rate (BD-rate) helpers.

bd_rate(): standard BD-rate (percent; negative = fewer bits) by piecewise-cubic (pchip) interpolation of
log10(rate) as a function of PSNR over the overlapping PSNR interval (as in common PCC/LIC tooling).

same_distortion_rate_change(): for codecs that are lossless at the same quantisation points (ELiC and
all our variants at identical posQ), distortions coincide and the BD-rate reduces to the mean log-ratio
of the rates; reported as a percentage.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import quad


def bd_rate(rate_anchor, psnr_anchor, rate_test, psnr_test) -> float:
    ra, pa = np.log10(np.asarray(rate_anchor, float)), np.asarray(psnr_anchor, float)
    rt, pt = np.log10(np.asarray(rate_test, float)), np.asarray(psnr_test, float)
    ia, it = np.argsort(pa), np.argsort(pt)
    fa = PchipInterpolator(pa[ia], ra[ia])
    ft = PchipInterpolator(pt[it], rt[it])
    lo, hi = max(pa.min(), pt.min()), min(pa.max(), pt.max())
    if hi <= lo:
        raise ValueError("no overlapping PSNR range")
    ia_, _ = quad(fa, lo, hi)
    it_, _ = quad(ft, lo, hi)
    return (10 ** ((it_ - ia_) / (hi - lo)) - 1) * 100


def same_distortion_rate_change(rate_anchor, rate_test) -> float:
    ra, rt = np.asarray(rate_anchor, float), np.asarray(rate_test, float)
    return (np.exp(np.mean(np.log(rt / ra))) - 1) * 100
