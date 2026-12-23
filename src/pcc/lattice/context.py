"""Decodable context for range coding on the acquisition graph (EXP-0138 onward; replaces model.build_context,
whose target angles were taken from the exact point and leaked its range, ANA-0010).

What the decoder has when it reaches point (laser k, firing j), in the firing (native) order, laser by laser:
  - side information: the motion compensation m (6) and the laser cones (a_k, c_k) of the frame, the sensor-frame
    start azimuth of every laser, and the step classes (the number of 0.09 deg units between consecutive returns of a
    laser; ANA-0010 counts their bits);
  - the voxels of every point decoded so far (all lasers above, the earlier firings of laser k).
Target ray: the cone of laser k at the predicted sensor azimuth theta_pred = median over the last M decoded points of
the laser of (decoded azimuth - unit * u) + unit * u_j (apex (0, 0, c_k), direction (cos, sin, a_k) normalised).
Symbol: the bin of the true point's position s along that ray, e = round(s / dr), dr = posQ / |d|_1. (Whether the
predicted ray passes through the true voxel - the lateral correction - is ANA-0010's part.)
Slots: the P previous firings of laser k; for each row above, the firings nearest in nominal azimuth.
Slot features (decoded only): valid, azimuth offset to the target ray, elevation offset to the target ray (at the
neighbour's distance), log of the neighbour's position projected on the target ray relative to the base prediction,
and that log position itself.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

from pcc.lattice.model import OFF_MM, wrap_pi

TWO_PI = 2.0 * math.pi
UNIT = math.radians(0.09)          # half of the normal firing step of the HDL-64E in KITTI (9 encoder ticks)
N_SLOT_FEAT = 5


def rot_apply(rv: torch.Tensor, v: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    th = rv.norm(dim=1, keepdim=True)
    k = rv / th.clamp_min(1e-30)
    if inverse:
        k = -k
    c, s = torch.cos(th), torch.sin(th)
    return v * c + torch.cross(k, v, dim=1) * s + k * (k * v).sum(1, keepdim=True) * (1 - c)


def tproxy(phi: torch.Tensor) -> torch.Tensor:
    return torch.remainder(phi - math.pi, TWO_PI) / TWO_PI - 0.5


_CONST: dict = {}


TILE_KEYS = ("sectors", "bands", "row_reach", "row_key", "stagger")


def with_tiling(base_kw: dict, main_kw: dict | None) -> dict:
    """The base model of the neighbours' surprise (HB-114) under the main model's cuts of the acquisition graph
    (sectors HB-151, laser bands HB-164, the rows-above reach HB-167). 2026-12-14: when the codec computes a decoded
    point's base bits, a neighbour across a cut may not be decoded yet, so training and the estimate must not let the
    base model see it either (before, the base model ignored the cuts in training - a small leak at the cuts for the
    sector models with the surprise feature, and a mismatch with the codec, whose local arrays hold undecoded rows
    there). Unchanged for an uncut main model."""
    out = dict(base_kw)
    for k in TILE_KEYS:
        v = (main_kw or {}).get(k)
        if v is None or (k == "sectors" and int(v) <= 1) or (k == "bands" and not v):
            continue
        out[k] = v
    return out


SENSOR_HEIGHT = 1.73                 # m, the KITTI Velodyne above the ground (HB-175's range proxy)


def head_range(a, r_max: float, ground: bool):
    """HB-175: the reference range of a laser's chain-head offsets (their step is posQ / this). Constant r_max, or with
    ground=True the laser's ground range from its elevation (tan = the cone slope a, side information): low lasers hit
    the ground a few metres away, where the nominal drift (~14 mrad) is below a voxel - their offsets then cost almost
    nothing - clamped to [4 m, r_max]. Works on tensors and arrays."""
    if not ground:
        return float(r_max)
    if torch.is_tensor(a):
        return (SENSOR_HEIGHT / (-a.double()).clamp_min(1e-3)).clamp(4.0, float(r_max))
    import numpy as _np
    return _np.clip(SENSOR_HEIGHT / _np.maximum(-_np.asarray(a, dtype=_np.float64), 1e-3), 4.0, float(r_max))


def geo_error(qd: torch.Tensor, o: torch.Tensor, d: torch.Tensor, lshat: torch.Tensor) -> torch.Tensor:
    """A point's own prediction error (geo_surprise, 2026-12-15): log of its decoded depth along its predicted ray
    (o, d) minus its base prediction's log, clamped to +-3. Training computes it for every row; the codec once the
    point is decoded (the same formula on the same decodable quantities)."""
    return (torch.log(((qd - o) * d).sum(1).clamp_min(0.05)) - lshat).clamp(-3, 3)


def _const(vals, dev, dtype=torch.int64) -> torch.Tensor:
    """A small constant tensor on the device, cached: no host-to-device copy (and no synchronisation) per call - the real
    codec calls build_context once per wavefront step (2026-12-11)."""
    key = (tuple(vals), str(dev), dtype)
    t = _CONST.get(key)
    if t is None:
        t = _CONST[key] = torch.tensor(list(vals), device=dev, dtype=dtype)
    return t


def undo_motion(m: torch.Tensor, p: torch.Tensor, dt: torch.Tensor | None = None,
                tt: torch.Tensor | None = None) -> torch.Tensor:
    """m (N, 6) per point (v, w per sweep); time from the file azimuth of p itself (KITTI), shifted by dt (N,), or
    given per point by tt (N,) (nuScenes, ADR-0016: the time from the side information, pcc.lattice.data_nuscenes)."""
    if tt is not None:
        t = tt[:, None]
    else:
        t = tproxy(torch.atan2(p[:, 1], p[:, 0]))[:, None]
        if dt is not None:
            t = t + dt[:, None]
    return rot_apply(t * m[:, 3:6], p - t * m[:, 0:3], inverse=True)


_RENDER = None


def _render_module():
    """pcc/models/context/render.py loaded from its file (2026-12-18): the package pcc.models.context imports the octree
    models (torchsparse, which needs a CUDA device at import), which the lattice coder does not need."""
    global _RENDER
    if _RENDER is None:
        import importlib.util
        f = Path(__file__).resolve().parents[1] / "models" / "context" / "render.py"
        spec = importlib.util.spec_from_file_location("pcc_lattice_render", f)
        _RENDER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_RENDER)
    return _RENDER


def prev_placement(b: dict, posq: float, temporal_render: bool = False, dedup: bool = False):
    """The previous scan (HB-119, EXP-0159) placed on this scan's lasers: its points decoded at the same posQ (b["pp"],
    their frame b["fid_pp"]), moved by the relative pose b["T"] into this scan's frame and sensor frame (b["mF"]), each
    put on the laser whose cone (b["ca"], b["cc"]) is nearest, with its azimuth on that laser's branch (b["th0F"]);
    sorted by (frame, laser, azimuth). Returns (qpp, fpp, lpp, azpp, srt, ks). build_context calls it per batch; the
    codec once per frame (2026-12-15) and passes the result as b["prev_pre"]."""
    pp, fpp = b["pp"], b["fid_pp"]
    Np = pp.shape[0]
    if not Np:
        e = pp.new_zeros((0,))
        return pp.new_zeros((0, 3)), fpp, fpp, e, fpp, e
    vpp = torch.round((pp * 1000.0 + OFF_MM) / posq)
    if dedup:
        # ANA-0024 (2026-12-18): the previous scan as the set of its occupied voxels in lexicographic order - the state
        # that both coders reconstruct (the octree gives the set without duplicates or order; the lattice's output is
        # reduced to it), per frame of the batch
        u = torch.unique(torch.cat([fpp[:, None].to(vpp.dtype), vpp], 1), dim=0)
        fpp, vpp = u[:, 0].to(fpp.dtype), u[:, 1:]
        Np = vpp.shape[0]
    cpp = (vpp * posq - OFF_MM) / 1000.0                         # decoded previous scan, its own frame
    if "pp2" in b and b["pp2"].shape[0]:
        # HB-168 (2026-12-17): the scan before it, decoded in its own frame and moved into the previous scan's frame
        # (pose b["T2"]), merged into the same cloud (the slots then pick from both)
        f2 = b["fid_pp2"]
        v2 = torch.round((b["pp2"] * 1000.0 + OFF_MM) / posq)
        if dedup:
            u2 = torch.unique(torch.cat([f2[:, None].to(v2.dtype), v2], 1), dim=0)
            f2, v2 = u2[:, 0].to(f2.dtype), u2[:, 1:]
        c2 = (v2 * posq - OFF_MM) / 1000.0
        T2 = b["T2"][f2]
        c2 = torch.einsum("nij,nj->ni", T2[:, :3, :3], c2) + T2[:, :3, 3]
        cpp, fpp = torch.cat([cpp, c2]), torch.cat([fpp, f2])
    Tm = b["T"][fpp]
    xpp = torch.einsum("nij,nj->ni", Tm[:, :3, :3], cpp) + Tm[:, :3, 3]
    if temporal_render and "paF" in b:
        # HB-143 (2026-12-10): the slots come from the previous scan rendered from this scan's sensor (its
        # acquisition graph's vertical edges cut by this scan's cones: points where this scan's lasers meet the
        # previous surface) instead of the raw moved points; frames without usable cones keep the raw points
        render_prev_torch = _render_module().render_prev_torch
        xs, fs = [], []
        for f_ in range(b["T"].shape[0]):
            sel = fpp == f_
            rend = None
            if bool(sel.any()) and int(torch.isfinite(b["paF"][f_]).sum()) >= 2 \
                    and int(torch.isfinite(b["caF"][f_]).sum()) >= 2:
                rend = render_prev_torch(cpp[sel], b["pmF"][f_], b["paF"][f_], b["pcF"][f_], b["T"][f_],
                                         b["mF"][f_], b["caF"][f_], b["ccF"][f_])
            if rend is None or len(rend) == 0:
                rend = xpp[sel]
            xs.append(rend)
            fs.append(torch.full((len(rend),), f_, dtype=torch.int64, device=rend.device))
        xpp, fpp = torch.cat(xs), torch.cat(fs)
    if "unit" in b or b.get("nusc_time", False):
        # nuScenes (HB-154, 2026-12-18): points are compensated to the sweep end and the sweep starts near azimuth pi
        # (pcc.lattice.data_nuscenes.sweep_time); a placed point is where this scan's lasers meet that surface, so its
        # time is the sweep time at its azimuth (decodable: the placed point itself)
        g_ = 0.05
        ttpp = (torch.remainder(torch.atan2(xpp[:, 1], xpp[:, 0]) - math.pi + g_, 2 * math.pi) - g_) / (2 * math.pi) - 1.0
        qpp = undo_motion(b["mF"][fpp], xpp, tt=ttpp)
    else:
        qpp = undo_motion(b["mF"][fpp], xpp, None if "dtF" not in b else b["dtF"][fpp])   # this scan's sensor frame
    rpp = torch.hypot(qpp[:, 0], qpp[:, 1])
    gpp = (qpp[:, 2:3] - (b["ca"][fpp] * rpp[:, None] + b["cc"][fpp])).abs()
    lpp = gpp.argmin(1)                                          # this scan's laser of each previous point
    th0pp = b["th0F"][fpp, lpp]
    azpp = th0pp + torch.remainder(torch.atan2(qpp[:, 1], qpp[:, 0]) - th0pp, 2 * math.pi)
    kpp = fpp.double() * 1000.0 + lpp.double() * 10.0 + azpp
    srt = torch.argsort(kpp)
    ks = kpp[srt]
    return qpp, fpp, lpp, azpp, srt, ks


def build_context(b: dict, posq: float, prev: int = 4,
                  rows_above: tuple = ((1, (-3, -2, -1, 0, 1, 2)), (2, (-2, -1, 0, 1))), M: int = 8,
                  order: str = "raster", planes: bool = False, nxt: int = 0, target: str = "bins",
                  selfsim: bool = False, hyp: bool = False, temporal: int = 0, lateral: bool = False,
                  azpred: str = "median", return_internal: bool = False, split: str = "point",
                  temporal_render: bool = False, sectors: int = 0, query: torch.Tensor | None = None,
                  ray_tol: float | None = None, bands: tuple | None = None, row_reach: int | None = None,
                  geo_surprise: bool = False, temporal_rows: tuple = (0,), temporal_scans: int = 1,
                  prev_dedup: bool = False, grid: int = 0, row_key: str = "nominal", temporal_both: int = 0,
                  az_feat: str = "decoded", grid_src: str = "decoded", grid_prev: str = "grid", head_offsets: float = 0.0,
                  head_ground: bool = False, lat_edge: bool = False, lat_canon: bool = False, lat_canon_rng: int = 0, lat_canon_tau: float = 0.0,
                  units: dict | None = None,
                  stagger: float = 0.0, laser_keep: int = 1, laser_flip: bool = False, h_off: float = 0.0,
                  hdr_table: str | None = None, temporal_motion: bool = False,
                  temporal_consistency: bool = False, temporal_fallback: bool = False) -> dict:
    """b: p (N,3) float64 file-frame points in native order; laser, fid (N,) int64; u (N,) float64 unit counts;
    th0 (N,) start azimuth of the point's laser; m (N,6), a (N,), c (N,) sensor parameters of the point's frame/laser.

    rows_above: (o, offsets) per row; o > 0 = the laser o rows above (k - o), o < 0 = below (k + |o|).
    laser_keep (HB-163): a data option (LatticeFrames keeps every k-th laser, renumbered); ignored here - the rows are
    the kept lasers' neighbours. laser_flip (HB-189): a data option too (bottom-first: the lasers renumbered from the
    lowest, so the rows "above" are the lasers physically below); ignored here.
    h_off (HB-192): a data option too (LatticeFrames(h_off): u / th0 from the beams' firing azimuths, b["h"] the
    point's laser's horizontal emitter offset). With b["h"], the decoded azimuths are the firing azimuths
    (observed - atan2(h, sqrt(rho^2 - h^2))) and the target ray starts at the emitter, h * (-sin, cos) of its
    predicted firing azimuth (KITTI's HDL-64E points carry +-2.6 cm offsets).
    order: "raster" (laser by laser, top first) or "interleave2" (EXP-0144: the even lasers first, in raster order,
    then the odd lasers, which see the decoded even rings above *and below*). A row slot is valid only if its point is
    decoded before the target. With "interleave2" a pass indicator is appended to the global features (6 instead of 5).
    planes (EXP-0146): append, for the planes through the decoded graph neighbours (L1, U, UL) and (L1, L2, U), the
    log range at which the target's ray crosses the plane relative to the base prediction, and a valid flag (+4).
    selfsim (EXP-0154, G10): append the prediction copied from the most similar earlier pattern of the same laser
    (among the 64 earlier firings, the one whose 4 previous decoded ranges relative to its own L1 best match the
    target's; prediction = L1 + that firing's increment) relative to the base prediction, a valid flag and the log
    match distance (+3). Raster order only.
    order "dyadicK" (HB-141): the firings in K + 1 dyadic levels, the coarsest first (see the code); with next > 0 the
    finer levels see both sides; for parallel decoding (fewer sequential steps).
    order "interleave_fire2" (EXP-0148): along every laser, the even returns first (all lasers, raster), then the odd
    returns, which see the previous *and next* firings (interpolation along the chain, where the range information
    is). nxt: number of "next firing" slots of the same laser (valid only if decoded before the target).
    Decoded-before rule: pass, then laser, then firing index (pass = 0 for raster).
    hyp (EXP-0156, L20 / L03 / L01, HB-115): physical hypotheses of where the target's surface is, each the position
    on the target ray: the plane through the decoded neighbours (L1, U, UL) (= L03's direction-reproducing weights
    with three neighbours), the plane through (L1, L2, U), the line through the two previous firings (L2 -> L1), and
    the self-similar copy (as selfsim). Returned as ls_hyp / ok_hyp (one extra mixture component each when the model
    has anchors) and appended to the global features (valid flag, log position relative to the base: +8).
    temporal (EXP-0159, L18 / G14, HB-119): that many extra slots (kind 200) from the previous scan, decoded at the same
    posQ and moved by the relative pose b["T"] into this scan's frame (side information: 6 numbers per scan): its
    points are placed on this scan's lasers (nearest cone) and the ones nearest in azimuth to the target's predicted
    ray become slots (and anchored components) like the graph neighbours. Needs LatticeFrames(temporal=True).
    lateral (EXP-0160, HB-91 / L04): also the lateral correction of the voxel (true voxel - the voxel of the predicted
    ray at the point's depth, the voxseg symbol's voxel; target "voxseg" only) per axis as a class 0..14 (-7..7;
    "lat_esc" marks the rare larger ones; 4% of the points at posQ 4 exceed +-1, ANA-0015) and its decodable features
    "lat_f" (12): where the ray's segment sits in
    that voxel per axis, |direction| per axis, log depth, the previous firing's correction (decoded) and its flag, the
    spread of the decoded azimuth offsets used for the predicted azimuth.
    azpred (EXP-0161, ANA-0015): "median" = the median of the M previous decoded offsets (EXP-0138 - 0160); "kalman" =
    the lattice's local phase as a random walk (0.05 mrad per return) observed through the previous decoded returns
    with noise = firing jitter (0.02 mrad) + the voxel quantisation at each one's decoded range: the steady-state gain
    of each observation, weights over the 32 previous returns of the laser (raster order only). Far away it follows the
    drift that the median lags (azimuth error 0.056 -> 0.024 mrad beyond 40 m, lateral correction 2.21 -> 1.93 bit at
    posQ 4).
    return_internal (EXP-0167, the real codec): also return out["int"] = the target ray (o, d), the base prediction
    shat, the predicted azimuth, and with target "voxseg" + lateral the decodable frame ray (o_f, d_f) and the spread
    of the azimuth offsets - what the decoder needs to enumerate the ray's voxels and build lat_f itself. Nothing
    else changes.
    query (2026-12-11, the real codec): the features of the rows `query` (indices into b) only - the targets of a
    wavefront step, whose local array holds mostly their decoded neighbours (~110 rows per target). The per-row
    quantities of all rows (decoded positions, azimuths, the Kalman gains' cumulative sum) are computed as before; the
    target side (predictors, slots, features, the ray) only for the query rows, and every output is per query row.
    lat_f's previous-firing correction is taken from row r - 1 only if that row is in the query too (else its flag is
    0): pass the targets' previous rows as well where lat_f is needed (the base model of HB-114). None: every row.
    bands (2026-12-14, ANA-0022 section 5, HB-164): the lasers cut into bands of consecutive lasers decoded in
    parallel - the band starts (laser indices, e.g. (16, 32, 48)); a laser does not see a row of another band (the
    band's top laser starts like the frame's top laser). With sectors, the parallel tiles are (sector, band).
    None: one band (unchanged).
    row_reach (2026-12-14, HB-167): the rows-above slots reach at most this many returns past the row's index at the
    predicted azimuth (offsets > row_reach are invalid), so the wavefront's lead can shrink to about row_reach + 2
    (video coding's wavefront: the above-right reach sets the lag). None: the offsets as configured (up to +5).
    geo_surprise (2026-12-15): one more slot feature, each neighbour's own prediction error - the log of its decoded
    depth along its own predicted ray minus its base prediction's log (the neighbour's surprise without the base
    model of HB-114: no second network per wavefront step). Full mode: computed for every row; query mode (the
    codec): read from b["geo_res"], stored by the codec as each point is decoded.
    temporal_rows (2026-12-16): the lasers (offsets from the target's) whose previous-scan points give temporal
    slots - (0,) = the same laser only (EXP-0159 onward); (-1, 0, 1) adds the previous scan's points on the cones
    above and below (the vertical neighbourhood of the previous scan, where an occlusion edge also shows).
    grid (2026-12-18, HB-166b, the review of 2026-12-17 section 3): the graph-free control with a fixed range-image
    window - the same slots, but on a 64 x grid image (a decoded row in the column of its decoded azimuth, the target
    at the column of its predicted azimuth, in 2 pi / grid) instead of the acquisition graph: the "previous" slots are the pixels 1..prev to the left on the target's row and
    the rows-above slots the pixels at the target's column + the offsets on the rows above; a slot is valid only if
    its pixel holds a decoded return (an empty pixel stays empty; of two returns in one pixel the first counts). The
    graph instead links returns (a missing firing is skipped) and aligns the rows above at the target's predicted
    azimuth. The ray prediction (Kalman azimuth) and the chain features (self-similar copy, the previous firing's
    lateral correction) are unchanged. Training / estimate only (not the query mode of the codec). 0: the graph.
    row_key (2026-12-18, HB-170): where the rows-above windows sit. "nominal" (EXP-0138 onward): the target's predicted
    azimuth (true scale, from its decoded returns) is searched among the row's *nominal* azimuths (start azimuth +
    0.09 deg x the step classes' sum) - but the sum of rounded steps drifts from the true azimuth (08: rms 10.6 mrad
    in the median frame, up to 93 mrad; a firing is 2.9 mrad), so on most frames 15-20% of the windows are off by
    several returns (the nearest row neighbour at the window's edge). "decoded": the row's returns ranked by their
    decoded azimuths (the rows above are decoded before the target; exact up to the voxel's size) and the window
    taken around the target's rank, within the target's tile (sectors / bands). The codec places its wavefront and
    local arrays the same way (FrameState.dec_c0). "smoothed" (HB-174): ranked by each return's smoothed azimuth (the
    Kalman posterior: its predicted azimuth updated with its own decoded azimuth), which keeps the firing order where
    the voxel blurs the decoded azimuth (coarse posQ). Training / estimate only.
    az_feat (HB-174): "decoded" (default) or "smoothed" - the azimuth of the frame's own neighbours in the slot feature
    dphi and in the choice of U / UL of the base prediction. grid_src (HB-166b / HB-174): the grid's columns from the
    decoded (default) or the smoothed azimuths. Training / estimate only.
    lat_canon (HB-221, 2026-12-23): the real codec renormalises the lateral classes over the canonical codes - codec
    only, ignored here.
    lat_edge (HB-176, 2026-12-18): the real codec's lateral escape from the model's edge classes - codec only, ignored
    here (the model is trained on the clamped classes either way).
    hdr_table (HB-194, 2026-12-19): the real codec's compact header table (codec.HDR_TABLES) - codec only, ignored.
    units (HB-177, 2026-12-19): the real encoder's choice of the returns' 0.09-deg units (codec.choose_units) - codec
    only, ignored here (the context reads whatever units the batch carries).
    stagger (HB-179, 2026-12-19): with sectors and bands, brick-laid tiles - band b's sector boundaries moved earlier in
    azimuth by b * stagger (degrees; no wrap, so a band's tail is one more short tile), and a target may read the rows of
    the band above (b - 1) in the tile with the same sector index, where its nominal azimuth lies in that tile (not in a
    tile's first `stagger`): that tile starts `stagger` later, and in the lock-step
    wavefront (every tile advances one return per laser per step, a band's bottom laser lags its top by (lasers - 1) *
    lead) it is decoded past the target's window wherever the target lies in it, if stagger >= (band lasers - 1 + 1) *
    lead firings (KITTI, bands of 8, lead 6: 48 firings = 8.0 deg). The band's top laser then has its rows above for
    ~80% of its returns instead of none, with the same number of steps. 0: the tiles of HB-151 / HB-164.
    head_offsets (HB-175, 2026-12-18): r_ref in m (0: off) - the chain heads' rays at nominal + their sent offsets
    (quantised to posQ / r_ref); see the code. Training computes the offsets from the true points.
    temporal_both (2026-12-18, HB-173): that many more temporal slots (kind 201) on the target's laser from the previous
    scan rendered from this scan's sensor (prev_placement(temporal_render=True): where this scan's lasers meet the
    previous surface), next to the raw previous points - the two cues cover different points. Training / estimate
    only (the codec would need the previous frame's side state for the rendering).
    """
    p, laser, fid, u = b["p"], b["laser"], b["fid"], b["u"]
    N = p.shape[0]
    dev = p.device
    ar = torch.arange(N, device=dev)
    full = query is None
    q = ar if full else query.to(dev)                         # the rows whose features are computed
    nq = q.shape[0]
    T_ = (lambda x: x) if full else (lambda x: x[q])          # a per-row array at the query rows
    fid_t, laser_t = T_(fid), T_(laser)
    same = lambda j: (j >= 0) & (j < N) & (fid[j.clamp(0, N - 1)] == fid_t) & (laser[j.clamp(0, N - 1)] == laser_t)

    # decoded points (voxel centres) in the sensor frame. b["p_dec"] (2026-12-11, training for the ray mode, HB-122):
    # the decoded side reads these positions instead of the true ones (the targets stay the true points)
    pdec = b["p_dec"] if "p_dec" in b else p
    vox = torch.round((pdec * 1000.0 + OFF_MM) / posq)
    cen = (vox * posq - OFF_MM) / 1000.0
    dtp = b.get("dt")                                          # per point time shift, None on KITTI
    ttp = b.get("tt")                                          # per point time from side information (nuScenes)
    qd = undo_motion(b["m"], cen, dtp, ttp)
    # the azimuth unit of u: KITTI 0.09 deg (UNIT); nuScenes (ADR-0016) one firing, 360 deg / firings per sweep, per
    # point in b["unit"] (pcc.lattice.data_nuscenes)
    unit = b["unit"] if "unit" in b else UNIT
    nom = b["th0"] + unit * u                                   # nominal azimuth (side info), unwrapped per laser
    hk = b.get("h")                                            # HB-192: horizontal emitter offsets (m), or None
    assert not (h_off and hk is None), "h_off: the batch carries no per-point offsets (LatticeFrames(h_off))"
    th_obs = torch.atan2(qd[:, 1], qd[:, 0])
    thd_obs = None
    if hk is not None:                                         # the decoded firing azimuth
        # HB-192: the laser's own chain (units, Kalman, ray) runs on firing azimuths; the links between lasers (the
        # rows-above windows, dphi) keep the observed ones - adjacent lasers have opposite offsets, so returns fired at
        # the same azimuth are 2h (5.2 cm) apart across the beam, while equal observed azimuths are the nearest points
        thd_obs = nom + wrap_pi(th_obs - nom)
        th_obs = th_obs - torch.atan2(hk, torch.sqrt((qd[:, 0] ** 2 + qd[:, 1] ** 2 - hk * hk).clamp_min(1e-6)))
    thd = nom + wrap_pi(th_obs - nom)                         # decoded azimuth on the laser's branch
    off = thd - unit * u

    # decoding order: pass, then laser, then firing index
    newseg = torch.ones(N, dtype=torch.bool, device=dev)
    newseg[1:] = (laser[1:] != laser[:-1]) | (fid[1:] != fid[:-1])
    seg_start = torch.cummax(torch.where(newseg, ar, torch.zeros_like(ar)), 0).values
    idx_in = ar - seg_start
    if order == "raster":
        pas = torch.zeros_like(laser)
    elif order == "interleave2":
        pas = laser % 2
    elif order == "interleave_fire2":
        pas = idx_in % 2
    elif order.startswith("dyadic"):
        # HB-141 (2026-12-09): firings in dyadic levels - pass 0 = every 2^K-th firing of each laser (decoded in order
        # along the laser, the sequential base), pass p = the firings with K - p trailing zeros in their index; a
        # finer pass sees the coarser passes on both sides, and its own firings of the same laser are independent
        # (decoded in parallel). Within a pass, the lasers above come first (a wavefront of 64 steps per pass).
        Kd = int(order[len("dyadic"):])
        lvl = torch.zeros_like(idx_in)
        for l_ in range(1, Kd + 1):
            lvl = torch.where(idx_in % (1 << l_) == 0, torch.full_like(lvl, l_), lvl)
        pas = Kd - lvl
    else:
        raise ValueError(f"order {order!r}")
    seq_in_pass = (pas == 0) if order.startswith("dyadic") else torch.ones_like(laser, dtype=torch.bool)
    # sectors (HB-151, 2026-12-11): the scan cut into S azimuth wedges (from the nominal azimuth, side information),
    # decoded independently and in parallel (like video slices / tiles) - a neighbour in another wedge is not decoded
    sec = None
    bnd = None
    if bands:
        b_st = torch.as_tensor(sorted(int(x) for x in bands), dtype=laser.dtype, device=dev)
        bnd = (laser[:, None] >= b_st[None, :]).sum(1)
    stag = bool(stagger) and bool(sectors) and sectors > 1 and bnd is not None
    cov = None
    if sectors and sectors > 1:
        rel = torch.remainder(nom - math.pi, 2 * math.pi)
        if stag:                                  # HB-179: brick-laid tiles (no clamp: a band's tail is one more tile)
            sh = math.radians(float(stagger))
            sec = torch.floor(sectors * (rel + bnd.to(rel.dtype) * sh) / (2 * math.pi)).long()
            # covered: the return's nominal azimuth lies in the band above's tile with its own sector index (that tile
            # started `stagger` later); elsewhere (a tile's first `stagger`) the band above is not read - it would be
            # the far start of that tile, and the codec would wait for it
            # and that tile really starts `stagger` after the target's own (not where both are cut by the scan start)
            Lp, bd = 2 * math.pi / sectors, bnd.to(rel.dtype)
            gap = (sec.to(rel.dtype) * Lp - (bd - 1) * sh).clamp_min(0) - (sec.to(rel.dtype) * Lp - bd * sh).clamp_min(0)
            cov = ((bnd > 0) & (torch.floor(sectors * (rel + (bd - 1) * sh) / (2 * math.pi)).long() == sec)
                   & (gap >= sh - 1e-9))
            if "xcov" in b:                       # HB-179 opportunistic form: the cover from a schedule (estimate only)
                assert full, "xcov: training / estimate only"
                cov = b["xcov"].to(dev).bool() & (bnd > 0)
        else:
            sec = torch.floor(sectors * rel / (2 * math.pi)).long().clamp(0, sectors - 1)
    sec_s = sec                                   # the sector index alone

    # laser bands (HB-164, 2026-12-14): a neighbour in another band is not decoded either; tile = (sector, band)
    if bands:
        sec = bnd if sec is None else sec * (len(b_st) + 1) + bnd

    pas_t, seq_t = T_(pas), T_(seq_in_pass)
    sec_t = None if sec is None else T_(sec)
    if stag:
        secs_t, bnd_t, cov_t = T_(sec_s), T_(bnd), T_(cov)
    xany = stag and "xcov" in b                   # the opportunistic cover: the band above in whichever tile
    if xany:                                      # the band above's sector index at each target's nominal azimuth
        sabove_t = torch.floor(sectors * (T_(rel) + (bnd_t.to(rel.dtype) - 1) * math.radians(float(stagger)))
                               / (2 * math.pi)).long()

    def _before(jc):
        return (pas[jc] < pas_t) | ((pas[jc] == pas_t) & ((laser[jc] < laser_t) |
                                                         ((laser[jc] == laser_t) & (jc < q) & seq_t)))

    def before(jc):
        b_ = _before(jc)
        if sec is None:
            return b_
        ok_ = sec[jc] == sec_t
        if stag:                                  # HB-179: the band above's tile with the same sector index
            ok_ = ok_ | (cov_t & ((sec_s[jc] == secs_t) | xany) & (bnd[jc] == bnd_t - 1))
        return b_ & ok_

    # (N, W) versions of same / before (2026-12-09: one call per slot block instead of one per slot; same values)
    def same2(J):
        JC = J.clamp(0, N - 1)
        return (J >= 0) & (J < N) & (fid[JC] == fid_t[:, None]) & (laser[JC] == laser_t[:, None])

    def before2(JC):
        pc, lc = pas_t[:, None], laser_t[:, None]
        b_ = (pas[JC] < pc) | ((pas[JC] == pc) & ((laser[JC] < lc) |
                                                  ((laser[JC] == lc) & (JC < q[:, None]) & seq_t[:, None])))
        if sec is None:
            return b_
        ok_ = sec[JC] == sec_t[:, None]
        if stag:
            ok_ = ok_ | (cov_t[:, None] & ((sec_s[JC] == secs_t[:, None]) | xany) & (bnd[JC] == bnd_t[:, None] - 1))
        return b_ & ok_

    # predicted azimuth of each firing from the M decoded points of the laser nearest in firing order
    shifts = list(range(1, M + 1)) if order == "raster" else [s_ for k in range(1, M + 1) for s_ in (k, -k)][: 2 * M]
    Jm = q[:, None] - _const(shifts, dev)[None, :]
    JmC = Jm.clamp(0, N - 1)
    okm = same2(Jm) & before2(JmC)
    vstack = torch.where(okm, off[JmC], torch.full_like(off[JmC], float("nan")))
    oks = list(okm.unbind(1))
    med = torch.nanmedian(vstack, dim=1).values
    if azpred == "kalman":
        if order != "raster":
            raise ValueError("azpred kalman: raster order only")
        Qk = (0.05e-3) ** 2
        Rk = (0.02e-3) ** 2 + (posq / 1000.0 / math.sqrt(12.0) / qd.norm(dim=1).clamp_min(0.5)) ** 2
        Pm = 0.5 * (Qk + torch.sqrt(Qk * Qk + 4.0 * Qk * Rk))                  # steady-state prior variance
        Kg = Pm / (Pm + Rk)                                                    # gain of each decoded return
        Cl = torch.cumsum(torch.log1p(-Kg.clamp(max=1 - 1e-9)), 0)
        Wk = 32
        Jk = q[:, None] - torch.arange(1, Wk + 1, device=dev)[None, :]
        JkC = Jk.clamp(0, N - 1)
        okk = same2(Jk) & before2(JkC)
        # weight of return j for the prediction at ar: K_j * prod_{k = j+1}^{ar-1} (1 - K_k)
        base = torch.where(q >= 1, Cl[(q - 1).clamp_min(0)], torch.zeros_like(T_(Cl)))
        Wt = torch.where(okk, Kg[JkC] * torch.exp(base[:, None] - Cl[JkC]), torch.zeros_like(Cl[JkC]))
        Vt = Wt * torch.where(okk, off[JkC], torch.zeros_like(off[JkC]))
        num = torch.zeros_like(T_(off))
        den = torch.zeros_like(T_(off))
        for t_ in range(Wk):                                   # the original order of the sums (bit-identical)
            num = num + Vt[:, t_]
            den = den + Wt[:, t_]
        kal = num / den.clamp_min(1e-30)
        med = torch.where(den > 0, kal, med)
    # without a decoded earlier return of the laser: the nominal azimuth (side information). Before 2026-12-11 this was
    # th0, the laser's start azimuth - the same value for the first return (u = 0), the only such return without
    # sectors; at a sector's first returns (HB-151) th0 pointed the ray to the wrong azimuth (+7 bits per point)
    unit_t = T_(unit) if torch.is_tensor(unit) else unit
    th_pred = torch.where(torch.stack(oks, 1).any(1), med + unit_t * T_(u), T_(nom))
    if head_offsets:
        # HB-175 (2026-12-18): a chain head (no decoded earlier return of its laser in its tile - the nominal fallback
        # above) aims at nominal + its own offset, sent per head quantised to D = posQ / head_offsets (one voxel at that
        # range, m). The nominal azimuth drifts (HB-169, ~14 mrad rms at the heads): the real codec paid 21 / 9 / 4
        # lateral bits per head at posQ 4 / 16 / 64 (74 / 27 / 6% escapes). The codec passes the decoded offsets in
        # b["head_off"] (NaN elsewhere); training and the estimate take them from the true points.
        is_head = ~torch.stack(oks, 1).any(1)
        Dh = posq / 1000.0 / head_range(T_(b["a"]), head_offsets, head_ground)
        if "head_off" in b:
            ho = T_(b["head_off"].to(dev).double())
            th_pred = torch.where(is_head & torch.isfinite(ho), T_(nom) + torch.nan_to_num(ho), th_pred)
        else:
            assert full, "head_offsets (HB-175): the query mode reads b['head_off'] (sent by the codec)"
            qh = undo_motion(b["m"], p, dtp, ttp)
            th_h = torch.atan2(qh[:, 1], qh[:, 0])
            if hk is not None:
                th_h = th_h - torch.atan2(hk, torch.sqrt((qh[:, 0] ** 2 + qh[:, 1] ** 2 - hk * hk).clamp_min(1e-6)))
            ho = torch.round(wrap_pi(th_h - nom) / Dh) * Dh
            th_pred = torch.where(is_head, nom + ho, th_pred)
    if "th_pred_ovr" in b:
        # HB-203 (2026-12-20, estimate only): predicted azimuths from outside, NaN = the computed one - the octree-first
        # hybrid's context-only returns enter the slots but not the lattice returns' phase (taken from their own rows)
        ov = T_(b["th_pred_ovr"].to(dev).to(th_pred.dtype))
        th_pred = torch.where(torch.isfinite(ov), ov, th_pred)
    # HB-174 (2026-12-18): each return's smoothed azimuth, the Kalman posterior = its prior th_pred updated with its own
    # decoded azimuth (decodable). At coarse posQ a voxel centre's azimuth is blurred (6.4 cm at 10 m = 0.37 deg, four
    # firing steps), so ranks of decoded azimuths misplace the rows-above window's centre (the true straddling pair of
    # the row above at ranks -1 / 0: 97 / 90 / 65% at posQ 4 / 16 / 64, smoothed 98 / 95 / 90%, 08); the smoothed
    # azimuth keeps the firing order and the laser's filtered phase.
    ths = None
    if row_key == "smoothed" or az_feat == "smoothed" or (grid and grid_src == "smoothed"):
        assert full and azpred == "kalman", "smoothed azimuths (HB-174): training / estimate only, Kalman azimuth"
        ths = th_pred + Kg * (thd - th_pred)
    if az_feat not in ("decoded", "smoothed") or grid_src not in ("decoded", "smoothed"):
        raise ValueError(f"az_feat {az_feat!r} / grid_src {grid_src!r}")

    # target ray (sensor frame) and the symbol
    a, c = T_(b["a"]), T_(b["c"])
    d = torch.stack([torch.cos(th_pred), torch.sin(th_pred), a], 1)
    d = d / d.norm(dim=1, keepdim=True)
    o = torch.zeros_like(d)
    o[:, 2] = c
    th_key = th_pred                                           # the target's azimuth for the links between lasers
    if hk is not None:                                         # HB-192: the beam starts at the emitter
        h_t = T_(hk)
        o[:, 0] = -h_t * torch.sin(th_pred)
        o[:, 1] = h_t * torch.cos(th_pred)
        # the rows ranked by their observed decoded azimuths: row_key "decoded" (the nominal key is a firing azimuth)
        assert row_key == "decoded" and az_feat == "decoded" and not grid, \
            "h_off (HB-192): row_key / az_feat decoded only"
        # its observed azimuth at the range of the laser's previous decoded return (10 m without one; decodable)
        jl = (q - 1).clamp_min(0)
        okl = same(q - 1) & before(jl)
        rho_l = torch.where(okl, torch.hypot(qd[jl, 0], qd[jl, 1]), torch.full_like(th_pred, 10.0)).clamp_min(0.5)
        th_key = th_pred + torch.atan2(h_t, torch.sqrt((rho_l * rho_l - h_t * h_t).clamp_min(1e-6)))
    p_t, m_t = T_(p), T_(b["m"])
    dtp_t = None if dtp is None else T_(dtp)
    ttp_t = None if ttp is None else T_(ttp)
    qt = undo_motion(m_t, p_t, dtp_t, ttp_t)                     # true point in the sensor frame (target only)
    s_true = ((qt - o) * d).sum(1).clamp_min(0.05)
    dr = (posq / 1000.0) / d.abs().sum(1)
    e = torch.round(s_true / dr)

    # slots; a neighbour counts only if decoded before the target
    idx, val, kind = [], [], []
    if grid:                                     # HB-166b: the fixed range-image window (pixels, not returns)
        assert full, "grid (HB-166b): training / estimate only"
        Wg = int(grid)
        # a decoded row sits in the column of its decoded azimuth, the target is looked up at the column of its
        # predicted azimuth (2026-12-18: not the nominal azimuths, which drift between lasers - HB-170 - and would
        # misalign the image's rows; so the control differs from the graph with row_key "decoded" only in pixels
        # against returns)
        cfac = Wg / (2 * math.pi)
        th_col = ths if grid_src == "smoothed" else thd   # HB-174: smoothed columns reach the true azimuth's
        col = torch.floor(torch.remainder(th_col, 2 * math.pi) * cfac).long().clamp(0, Wg - 1)
        pk_s, ord_s = torch.sort((fid * 128 + laser) * Wg + col, stable=True)
        first = torch.ones_like(pk_s, dtype=torch.bool)
        first[1:] = pk_s[1:] != pk_s[:-1]
        gk, gi = pk_s[first], ord_s[first]        # occupied pixels (sorted keys) and their first return
        col_t = torch.floor(torch.remainder(th_pred, 2 * math.pi) * cfac).long().clamp(0, Wg - 1)

        def pix(lz, cz):                          # (nq, W) lasers / columns -> the pixel's return, occupied
            key_ = (fid_t[:, None] * 128 + lz) * Wg + torch.remainder(cz, Wg)
            j_ = torch.searchsorted(gk, key_).clamp(max=len(gk) - 1)
            hit = (gk[j_] == key_) & (lz >= 0)
            return torch.where(hit, gi[j_], torch.zeros_like(j_)), hit
    assert grid_prev in ("grid", "graph"), grid_prev
    if prev and grid and grid_prev == "grid":
        # grid_prev "graph" (2026-12-21, the review of 12-21 section 3.2, ANA-0026): only the rows above come from the
        # pixels, the laser's own history from the graph (its previous returns) - separates the two parts of 0246's loss
        Jp, hit = pix(laser_t[:, None].expand(-1, prev), col_t[:, None] - torch.arange(1, prev + 1, device=dev)[None, :])
        idx += list(Jp.unbind(1))
        val += list((hit & before2(Jp)).unbind(1))
        kind += [0] * prev
    elif prev:
        Jp = q[:, None] - torch.arange(1, prev + 1, device=dev)[None, :]
        JpC = Jp.clamp_min(0)
        idx += list(JpC.unbind(1))
        val += list((same2(Jp) & before2(JpC)).unbind(1))
        kind += [0] * prev
    for k in range(1, nxt + 1):
        j = q + k
        jc = j.clamp(0, N - 1)
        idx.append(jc)
        val.append(same(j) & before(jc))
        kind.append(100)                                          # same laser, next firing
    key = fid.double() * 1000.0 + laser.double() * 10.0 + nom
    if row_key in ("decoded", "smoothed"):       # HB-170: the rows ranked by their decoded (HB-174 smoothed) azimuths
        # within the target's tile (sector / band): the codec's local arrays hold undecoded rows of other tiles, whose
        # decoded azimuths are not known (they are never valid slots, but would shift the ranks)
        tile = sec if sec is not None else torch.zeros_like(laser)
        tile_t = T_(tile)
        rk_s, rk_perm = torch.sort(fid.double() * 1e7 + laser.double() * 1e5 + tile.double() * 20.0
                                   + (ths if row_key == "smoothed" else (thd if thd_obs is None else thd_obs)))
    elif row_key != "nominal":
        raise ValueError(f"row_key {row_key!r}")
    for o_, offs in rows_above:
        if grid:                                  # HB-166b: the pixels at the target's column + offs on that row
            Jr, hit = pix((laser_t - o_)[:, None].expand(-1, len(offs)), col_t[:, None] + _const(offs, dev)[None, :])
            okr_ = hit & before2(Jr)
            if row_reach is not None:
                okr_ = okr_ & (_const(offs, dev) <= int(row_reach))[None, :]
            idx += list(Jr.unbind(1))
            val += list(okr_.unbind(1))
            kind += [o_] * len(offs)
            continue
        if row_key in ("decoded", "smoothed"):
            tt_ = tile_t
            if stag:                              # HB-179: the row's own band, the target's sector index
                brow = ((laser_t - o_)[:, None] >= b_st[None, :]).sum(1)
                tt_ = secs_t * (len(b_st) + 1) + brow
                if xany:                          # opportunistic: the band above's tile at the target's azimuth
                    tt_ = torch.where(brow == bnd_t - 1, sabove_t * (len(b_st) + 1) + brow, tt_)
            j0 = torch.searchsorted(rk_s, fid_t.double() * 1e7 + (laser_t - o_).double() * 1e5 + tt_.double() * 20.0
                                    + th_key)
            Jr = j0[:, None] + _const(offs, dev, j0.dtype)[None, :]          # ranks
            JrC = rk_perm[Jr.clamp(0, N - 1)]                                 # the rows at those ranks
        else:
            assert not stag, "stagger (HB-179): row_key decoded / smoothed"
            j0 = torch.searchsorted(key, fid_t.double() * 1000.0 + (laser_t - o_).double() * 10.0 + th_key)
            Jr = j0[:, None] + _const(offs, dev, j0.dtype)[None, :]
            JrC = Jr.clamp(0, N - 1)
        okr_ = ((Jr >= 0) & (Jr < N) & (fid[JrC] == fid_t[:, None]) & (laser[JrC] == (laser_t - o_)[:, None])
                & before2(JrC))
        if row_reach is not None:                                 # HB-167: no slot past the reach (a shorter lead)
            okr_ = okr_ & (_const(offs, dev, j0.dtype) <= int(row_reach))[None, :]
        idx += list(JrC.unbind(1))
        val += list(okr_.unbind(1))
        kind += [o_] * len(offs)
    tha = ths if az_feat == "smoothed" else (thd if thd_obs is None else thd_obs)   # HB-174: the slots' azimuths
    qd_all, thd_all = qd, tha
    if temporal:
        if "prev_pre" in b:                       # the codec: one previous scan, placed once per frame (prev_placement)
            qpp, fpp, lpp, azpp, srt, ks = b["prev_pre"]
            fid_l = torch.zeros_like(fid_t)        # the local arrays number their targets as frames; one previous scan
        else:
            qpp, fpp, lpp, azpp, srt, ks = prev_placement(b, posq, temporal_render, dedup=prev_dedup)
            fid_l = fid_t
        Np = qpp.shape[0]
        if Np:
            for dl in temporal_rows:
                lt_ = laser_t + int(dl)
                # the placed points carry observed azimuths: the target's observed key (th_pred without offsets)
                j0 = torch.searchsorted(ks, fid_l.double() * 1000.0 + lt_.double() * 10.0 + th_key)
                for a_ in range(-(temporal // 2), temporal - temporal // 2):
                    j = (j0 + a_).clamp(0, Np - 1)
                    jj = srt[j]
                    # within 4 azimuth units of the predicted ray: KITTI 4 x 0.09 deg; nuScenes (HB-154) 4 firings
                    okt = (fpp[jj] == fid_l) & (lpp[jj] == lt_) & ((azpp[jj] - th_key).abs() < 4 * unit_t)
                    idx.append(N + jj)
                    val.append(okt)
                    kind.append(200)
            qd_all = torch.cat([qd, qpp])
            thd_all = torch.cat([thd_all, azpp])
        else:
            for _ in range(temporal * len(temporal_rows)):
                idx.append(torch.zeros_like(q))
                val.append(torch.zeros_like(laser_t, dtype=torch.bool))
                kind.append(200)
        if temporal_both:                         # HB-173: the rendered previous scan as well, on the target's laser
            assert "prev_pre" not in b, "temporal_both: training / estimate only"
            qpr, fpr, lpr, azpr, srtr, ksr = prev_placement(b, posq, True, dedup=prev_dedup)
            Nr = qpr.shape[0]
            if Nr:
                base_ = qd_all.shape[0]
                j0 = torch.searchsorted(ksr, fid_l.double() * 1000.0 + laser_t.double() * 10.0 + th_key)
                for a_ in range(-(temporal_both // 2), temporal_both - temporal_both // 2):
                    j = (j0 + a_).clamp(0, Nr - 1)
                    jj = srtr[j]
                    okr = (fpr[jj] == fid_l) & (lpr[jj] == laser_t) & ((azpr[jj] - th_key).abs() < 4 * unit_t)
                    idx.append(base_ + jj)
                    val.append(okr)
                    kind.append(201)
                qd_all = torch.cat([qd_all, qpr])
                thd_all = torch.cat([thd_all, azpr])
            else:
                for _ in range(temporal_both):
                    idx.append(torch.zeros_like(q))
                    val.append(torch.zeros_like(laser_t, dtype=torch.bool))
                    kind.append(201)
    nb = torch.stack(idx, 1)
    ok = torch.stack(val, 1)
    kind_l = list(kind)                                           # host copy: the column groups without a sync

    rel = qd_all[nb] - o[:, None, :]                              # neighbours relative to the target ray's apex
    s_nb = (rel * d[:, None, :]).sum(2).clamp_min(0.05)          # position projected on the target ray
    perp = rel - s_nb[..., None] * d[:, None, :]
    ez = torch.stack([-d[:, 0] * d[:, 2], -d[:, 1] * d[:, 2], d[:, 0] ** 2 + d[:, 1] ** 2], 1)   # "up" across the ray
    ez = ez / ez.norm(dim=1, keepdim=True).clamp_min(1e-9)
    dele = (perp * ez[:, None, :]).sum(2) / s_nb                   # elevation offset (rad)
    dphi = wrap_pi(thd_all[nb] - th_key[:, None])

    # base prediction: LOCO-I median of L (previous firing), U (nearest of the nearest decoded row: |o| = 1, else 2),
    # UL (that row's point nearest to L)
    prev_cols = _const([i_ for i_, k_ in enumerate(kind_l) if k_ == 0], dev)
    firstL = torch.where(ok[:, prev_cols], _const(range(len(prev_cols)), dev)[None].expand(nq, -1),
                         torch.full((nq, len(prev_cols)), 10**6, device=dev)).min(1).values
    L_ok = firstL < 10**6
    Lcol = prev_cols[firstL.clamp(max=len(prev_cols) - 1)]
    sL = s_nb.gather(1, Lcol[:, None])[:, 0]
    iL = Lcol                                                       # column of L (for UL)
    near_rows = _const([i_ for i_, k_ in enumerate(kind_l) if abs(k_) == 1], dev)
    far_rows = _const([i_ for i_, k_ in enumerate(kind_l) if abs(k_) == 2], dev)
    row1 = near_rows if len(near_rows) else far_rows
    if len(row1):
        okr = ok[:, row1]
        if len(near_rows) and len(far_rows):                      # rows |o| = 1 if any is decoded, else |o| = 2
            use_far = ~okr.any(1)
            row_all = torch.cat([near_rows, far_rows])
            okr = torch.cat([okr & ~use_far[:, None], ok[:, far_rows] & use_far[:, None]], 1)
            row1 = row_all
        dd = dphi[:, row1].abs().masked_fill(~okr, float("inf"))
        iU = dd.argmin(1, keepdim=True)
        sU = s_nb[:, row1].gather(1, iU)[:, 0]
        U_ok = okr.any(1)
        nbL = nb.gather(1, iL[:, None])[:, 0]
        dl = wrap_pi(tha[nb[:, row1]] - tha[nbL][:, None]).abs().masked_fill(~okr, float("inf"))
        iUL = dl.argmin(1, keepdim=True)
        sUL = s_nb[:, row1].gather(1, iUL)[:, 0]
        PU = qd[nb[:, row1].gather(1, iU)[:, 0]]
        PUL = qd[nb[:, row1].gather(1, iUL)[:, 0]]
        med3 = torch.stack([sL, sU, (sL + sU - sUL).clamp(0.5, 150.0)], 1).median(1).values
        shat = torch.where(L_ok & U_ok, med3, torch.where(L_ok, sL, torch.where(U_ok, sU, torch.full_like(sL, 10.0))))
    else:
        shat = torch.where(L_ok, sL, torch.full_like(sL, 10.0))
    if temporal and temporal_fallback:
        # HB-213 (2026-12-22): a return without its laser's history (a chain start: the first return of a laser or of a
        # tile's sector) takes the base prediction from the previous scan - the placed point on its own laser nearest in
        # azimuth (temporal row 0) - instead of the row above (0256's context: median range error 4.31% from the row
        # above, 1.05% from the previous scan, closer on 80%). Decodable: the placed previous scan is known.
        trows_ = list(temporal_rows)
        if 0 in trows_:
            c0 = len(kind_l) - (len(trows_) - trows_.index(0)) * temporal - (int(temporal_both) if temporal_both else 0)
            tcols = _const(range(c0, c0 + temporal), dev)
            assert all(kind_l[int(c)] == 200 for c in tcols.tolist()), "temporal_fallback: the temporal slots' columns"
            okt_ = ok[:, tcols]
            dd_t = dphi[:, tcols].abs().masked_fill(~okt_, float("inf"))
            it_ = dd_t.argmin(1, keepdim=True)
            sT = s_nb[:, tcols].gather(1, it_)[:, 0]
            T_ok = okt_.any(1)
            shat = torch.where(~L_ok & T_ok, sT, shat)
    if nxt > 0:                                                    # interpolation along the chain
        ncol = [i_ for i_, k_ in enumerate(kind_l) if k_ == 100][0]
        both = ok[:, 0] & ok[:, ncol]
        shat = torch.where(both, 0.5 * (s_nb[:, 0] + s_nb[:, ncol]), shat)
    lshat = torch.log(shat)
    ls_nb = torch.log(s_nb)
    f_slot = torch.stack([
        ok.double(),
        (dphi / 3e-3).clamp(-30, 30),
        (dele / 3e-3).clamp(-30, 30),
        (ls_nb - lshat[:, None]).clamp(-3, 3),
        ls_nb / 4.0,
    ], 2) * ok[..., None].double()
    if geo_surprise:                                  # each neighbour's own prediction error (decodable, no 2nd net)
        if "geo_res" in b:                            # the codec: stored as each point was decoded (geo_error)
            res_all = b["geo_res"].to(dev).double()
        else:
            assert full, "geo_surprise: the query mode reads b['geo_res'] (stored by the codec)"
            res_all = geo_error(qd, o, d, lshat)      # every row is a query row here
        inside = nb < N
        rn = res_all[nb.clamp(max=N - 1)]
        fg = torch.where(ok & inside, torch.log1p(rn.abs() / 0.01) / 2.0, torch.zeros_like(rn))
        f_slot = torch.cat([f_slot, fg[..., None]], 2)
    gl = [lshat / 4.0, torch.full_like(lshat, math.log2(posq) / 6.0), torch.sin(th_pred), torch.cos(th_pred), a * 3.0]
    if order != "raster":
        gl.append(pas_t.double())
    if planes:
        PL1, PL2 = qd[nb[:, 0]], qd[nb[:, 1]]
        have_rows = len(row1) > 0
        for (P0, P1, P2, okp) in [(PL1, PU, PUL, L_ok & U_ok) if have_rows else (PL1, PL1, PL1, torch.zeros_like(L_ok)),
                                  (PL1, PL2, PU, L_ok & ok[:, 1] & U_ok) if have_rows else (PL1, PL1, PL1, torch.zeros_like(L_ok))]:
            nrm = torch.cross(P1 - P0, P2 - P0, dim=1)
            nn_ = nrm.norm(dim=1)
            den = (nrm * d).sum(1)
            sp = (nrm * (P0 - o)).sum(1) / torch.where(den.abs() > 1e-12, den, torch.full_like(den, 1e-12))
            okp = okp & (nn_ > 1e-9) & (den.abs() > 0.05 * nn_) & (sp > 0.5) & (sp < 150.0)
            gl.append(okp.double())
            gl.append(torch.where(okp, (torch.log(sp.clamp(0.5, 150.0)) - lshat).clamp(-3, 3), torch.zeros_like(lshat)))
    if selfsim or hyp:
        D = 4
        rdd = qd.norm(dim=1)                                       # decoded distance from the sensor (decodable)
        def sm(j):                                                 # an earlier return of the laser, same sector
            jc_ = j.clamp(0, N - 1)
            r_ = (j >= 0) & (j < N) & (fid[jc_] == fid_t) & (laser[jc_] == laser_t)
            return r_ if sec is None else r_ & (sec[jc_] == sec_t)
        hist = torch.stack([rdd[(q - 1 - t_).clamp_min(0)] for t_ in range(D)], 1)
        okh = torch.stack([sm(q - 1 - t_) for t_ in range(D)], 1).all(1)
        tmpl = hist - hist[:, :1]
        best = torch.full_like(T_(rdd), float("inf"))
        inc = torch.zeros_like(T_(rdd))
        # the 64 earlier firings in chunks of 16 (2026-12-15: one call per chunk instead of per firing - fewer small
        # operations per wavefront step); the first minimum wins as in the firing-by-firing scan (argmin returns the
        # first minimal index within a chunk, a later chunk replaces only a strictly smaller distance), so the
        # values are the same
        def sm2(J):                                                # sm for (nq, W) indices
            JC_ = J.clamp(0, N - 1)
            r_ = (J >= 0) & (J < N) & (fid[JC_] == fid_t[:, None]) & (laser[JC_] == laser_t[:, None])
            return r_ if sec is None else r_ & (sec[JC_] == sec_t[:, None])
        for s0 in range(2, 66, 16):
            sh = torch.arange(s0, s0 + 16, device=dev)
            cj = q[:, None] - sh[None, :]                                   # (nq, 16)
            okc = sm2(cj) & sm2(cj - D) & okh[:, None]
            cjc = cj.clamp_min(0)
            th_ = torch.stack([rdd[(cjc - 1 - t_).clamp_min(0)] for t_ in range(D)], 2)   # (nq, 16, D)
            dist = ((th_ - th_[..., :1]) - tmpl[:, None, :]).pow(2).sum(2).masked_fill(~okc, float("inf"))
            ic = dist.argmin(1, keepdim=True)
            dmin = dist.gather(1, ic)[:, 0]
            cjm = cjc.gather(1, ic)[:, 0]
            better = dmin < best
            best = torch.where(better, dmin, best)
            inc = torch.where(better, rdd[cjm] - rdd[(cjm - 1).clamp_min(0)], inc)
        oks = torch.isfinite(best) & L_ok
        pred_s = (sL + inc).clamp(0.5, 150.0)
        if selfsim:
            gl.append(oks.double())
            gl.append(torch.where(oks, (torch.log(pred_s) - lshat).clamp(-3, 3), torch.zeros_like(lshat)))
            gl.append(torch.where(oks, torch.log10(best.clamp_min(1e-8)) / 4.0, torch.zeros_like(lshat)))
    ls_hyp = ok_hyp = None
    if hyp:
        if not len(row1):
            # HB-166 (2026-12-14): the chain-only control keeps the hypotheses of the laser's own chain (the line through
            # the two previous firings, the self-similar copy); the planes through the row above (U, UL) are invalid
            PU = PUL = qd[nb[:, 0]]
            U_ok = torch.zeros_like(L_ok)
        P_1, P_2 = qd[nb[:, 0]], qd[nb[:, 1]]
        hs, hok = [], []
        for (P0, Pa, Pb, okp) in [(P_1, PU, PUL, ok[:, 0] & U_ok), (P_1, P_2, PU, ok[:, 0] & ok[:, 1] & U_ok)]:
            nrm = torch.cross(Pa - P0, Pb - P0, dim=1)
            nn_ = nrm.norm(dim=1)
            den = (nrm * d).sum(1)
            sp = (nrm * (P0 - o)).sum(1) / torch.where(den.abs() > 1e-12, den, torch.full_like(den, 1e-12))
            hok.append(okp & (nn_ > 1e-9) & (den.abs() > 0.05 * nn_) & (sp > 0.5) & (sp < 150.0))
            hs.append(sp)
        # the line through the two previous firings, at its closest approach to the target ray
        w = P_1 - P_2
        r0 = P_1 - o
        aa, bb = (w * w).sum(1), (w * d).sum(1)
        dd_, ee = (w * r0).sum(1), (d * r0).sum(1)
        den = aa - bb * bb
        tt = (bb * ee - dd_) / torch.where(den > 1e-12, den, torch.full_like(den, 1e-12))
        sl = ee + tt * bb
        gap = (r0 + tt[:, None] * w - sl[:, None] * d).norm(dim=1)
        hok.append(ok[:, 0] & ok[:, 1] & (den > 1e-10) & (tt.abs() < 5.0) & (gap < 0.05 + 0.01 * sl.abs())
                   & (sl > 0.5) & (sl < 150.0))
        hs.append(sl)
        hok.append(oks)
        hs.append(pred_s)
        ok_hyp = torch.stack(hok, 1)
        hs_ = torch.nan_to_num(torch.stack(hs, 1), nan=1.0, posinf=150.0, neginf=0.5).clamp(0.5, 150.0)
        ls_hyp = torch.where(ok_hyp, torch.log(hs_), lshat[:, None].expand_as(hs_))   # finite where invalid
        for h_ in range(ok_hyp.shape[1]):
            gl.append(ok_hyp[:, h_].double())
            gl.append(torch.where(ok_hyp[:, h_], (ls_hyp[:, h_] - lshat).clamp(-3, 3), torch.zeros_like(lshat)))
    if temporal and temporal_motion:
        # HB-210 (2026-12-21): the temporal edges' reliability - the scans' relative motion seen from the target's
        # predicted point: the previous sensor origin in this frame (T's translation; side information) split along and
        # across the predicted ray, over the predicted range (the motion parallax), and the displacement itself. A
        # scan without a previous one: T = identity, all zero. Training / estimate path (b["T"] per frame).
        if "tq" in b:                         # the codec: one frame, the decoded pose's translation (FrameState.tq)
            tv = b["tq"].to(device=d.device, dtype=d.dtype)[None].expand(d.shape[0], 3)
        else:
            assert "T" in b and "prev_pre" not in b, "temporal_motion: the batch's relative poses (or the codec's tq)"
            tv = b["T"][fid_t][:, :3, 3].to(d.dtype)
        along = (tv * d).sum(1)
        across = (tv - along[:, None] * d).norm(dim=1)
        gl.append(torch.log((across / shat).clamp_min(1e-4)) / 4.0)
        gl.append((along / shat).clamp(-0.5, 0.5) * 4.0)
        gl.append(torch.log(tv.norm(dim=1).clamp_min(1e-3)) / 4.0)
    if temporal and temporal_consistency:
        # HB-211 (2026-12-21): how well the previous scan explains the decoded neighbourhood - for the target's L1 (its
        # laser's previous return) and U (the row above's return of the base prediction), the relative range residual
        # of the nearest placed previous point on that return's laser (by azimuth): log10 of it (scaled) and a valid
        # flag each. Decodable: L1 and U are decoded before the target, the placed previous scan is known. The fit is
        # spatially coherent (KITTI dev: P(target's residual < 0.3%) 0.235 overall, 0.59 when L1's is, 0.70 when both)
        zt = torch.zeros(nq, dtype=lshat.dtype, device=dev)
        jl = nb.gather(1, Lcol[:, None])[:, 0]
        pairs = [(jl, L_ok)]
        if len(row1):
            pairs.append((nb[:, row1].gather(1, iU)[:, 0], U_ok))
        else:
            pairs.append((jl, torch.zeros_like(L_ok)))
        for j_, okj in pairs:
            val_ = torch.zeros_like(okj)
            r_ = zt
            if Np:
                jc = j_.clamp(0, N - 1)
                azj = (thd_obs if thd_obs is not None else thd)[jc]
                lj = laser[jc]
                key = fid_l.double() * 1000.0 + lj.double() * 10.0 + azj
                j0 = torch.searchsorted(ks, key).clamp(1, Np - 1)
                c0, c1 = srt[j0 - 1], srt[j0]
                m0 = (fpp[c0] == fid_l) & (lpp[c0] == lj)
                m1 = (fpp[c1] == fid_l) & (lpp[c1] == lj)
                d0 = torch.where(m0, (azpp[c0] - azj).abs(), torch.full_like(azj, 1e9))
                d1 = torch.where(m1, (azpp[c1] - azj).abs(), torch.full_like(azj, 1e9))
                cj = torch.where(d1 < d0, c1, c0)
                near = torch.minimum(d0, d1) < 4 * unit_t           # within the temporal slots' window
                rj = torch.hypot(qd[jc, 0], qd[jc, 1]).clamp_min(0.5)
                rp = torch.hypot(qpp[cj, 0], qpp[cj, 1])
                r_ = ((rj - rp).abs() / rj).to(lshat.dtype)
                val_ = okj & (j_ < N) & near
            gl.append(torch.where(val_, torch.log10(r_.clamp(1e-4, 1.0)) / 2.0 + 2.0, zt))
            gl.append(val_.to(lshat.dtype))
    f_glob = torch.stack(gl, 1)
    if target == "bins":                     # uniform bins of width dr (training loss of EXP-0138 - 0149)
        lo = torch.log(((e - 0.5) * dr).clamp_min(1e-4))
        hi = torch.log((e + 0.5) * dr)
    elif target == "voxseg":                 # the predicted ray's segment inside the voxel at the true depth (real codec)
        if lateral:
            # decodable motion time (EXP-0160 on): from the base prediction's point on the ray, not the true point (the
            # two differ by the lateral offset only; EXP-0151 / 0152 used the true point's azimuth - no effect on the
            # model's inputs, a negligible one on the segment boundaries)
            xs = o + shat[:, None] * d
            t0 = tproxy(torch.atan2(xs[:, 1], xs[:, 0]))[:, None] + (0.0 if dtp_t is None else dtp_t[:, None])
            xf0 = rot_apply(t0 * m_t[:, 3:6], xs) + t0 * m_t[:, 0:3]
            t_ = tproxy(torch.atan2(xf0[:, 1], xf0[:, 0]))[:, None] + (0.0 if dtp_t is None else dtp_t[:, None])
            if ttp_t is not None:
                t_ = ttp_t[:, None]
        else:
            t_ = tproxy(torch.atan2(p_t[:, 1], p_t[:, 0]))[:, None] + (0.0 if dtp_t is None else dtp_t[:, None])
        rv_ = t_ * m_t[:, 3:6]
        o_f = rot_apply(rv_, o) + t_ * m_t[:, 0:3]
        d_f = rot_apply(rv_, d)
        # split (HB-145, 2026-12-10): which ray voxel carries the point. "point": the true point's projection on the ray
        # (EXP-0161 - 0182) - it depends on the point's position inside its voxel, which the decoder never sees, so the
        # (ray voxel, lateral correction) pair of one voxel varies with sub-voxel noise; "center": the voxel centre's
        # projection - one pair per voxel
        pt = p_t if split == "point" else (torch.round((p_t * 1000.0 + OFF_MM) / posq) * posq - OFF_MM) / 1000.0
        s_f = ((pt - o_f) * d_f).sum(1)
        vp = torch.round(((o_f + s_f[:, None] * d_f) * 1000.0 + OFF_MM) / posq)
        vlo = (vp * posq - posq / 2 - OFF_MM) / 1000.0
        dd = torch.where(d_f.abs() < 1e-12, torch.full_like(d_f, 1e-12), d_f)
        t1, t2 = (vlo - o_f) / dd, (vlo + posq / 1000.0 - o_f) / dd
        tin_v = torch.minimum(t1, t2).max(1).values
        tout_v = torch.maximum(t1, t2).min(1).values
        if split == "ray":
            # HB-221 (2026-12-23, the codec's lat_canon 2): a voxel the ray crosses is carried by its own segment with
            # lateral 0 (the others by the centre's projection, as "center"); the codec's on_ray / seg_of rule
            vt_ = torch.round((p_t * 1000.0 + OFF_MM) / posq)
            vlt = (vt_ * posq - posq / 2 - OFF_MM) / 1000.0
            u1, u2 = (vlt - o_f) / dd, (vlt + posq / 1000.0 - o_f) / dd
            tin_t = torch.minimum(u1, u2).max(1).values
            tout_t = torch.maximum(u1, u2).min(1).values
            onr = (tout_t - tin_t > 1e-9) & (tout_t > 0.02) & (tin_t < 200.0)
            vp = torch.where(onr[:, None], vt_, vp)
            tin_v = torch.where(onr, tin_t, tin_v)
            tout_v = torch.where(onr, tout_t, tout_v)
        lo = torch.log(tin_v.clamp_min(1e-4))
        hi = torch.log(tout_v.clamp_min(2e-4))
        hi = torch.maximum(hi, lo + 1e-9)
        if ray_tol is not None and not return_internal:
            # HB-158 (2026-12-14): the 2 cm condition's objective for training - the depth interval along the frame ray
            # that keeps the point within ray_tol (the ray mode's lateral steps of 12 mm leave at most 8.5 mm across
            # the ray), instead of the true voxel's segment. The codec never reads lo / hi (return_internal)
            s_t = ((p_t - o_f) * d_f).sum(1)
            perp = (p_t - o_f - s_t[:, None] * d_f).norm(dim=1).clamp(max=0.0085)
            a_t = torch.sqrt((ray_tol ** 2 - perp ** 2).clamp_min(1e-8))
            lo = torch.log((s_t - a_t).clamp_min(1e-4))
            hi = torch.maximum(torch.log((s_t + a_t).clamp_min(2e-4)), lo + 1e-9)
        if lateral:
            vt = torch.round((p_t * 1000.0 + OFF_MM) / posq)
            dvox = vt - vp
            lat_esc = (dvox.abs() > 7).any(1)                            # rare (|correction| > 7 voxels on an axis)
            lat_cls = (dvox.clamp(-7, 7) + 7).long()                      # (N, 3), 15 classes per axis
            mid = o_f + (0.5 * (tin_v + tout_v))[:, None] * d_f
            frac = ((mid * 1000.0 + OFF_MM) / posq - vp).clamp(-1, 1)
            if full:
                j1 = (ar - 1).clamp_min(0)
                okp = same(ar - 1) & before(j1)
                dprev = torch.where(okp[:, None], dvox[j1].clamp(-1, 1), torch.zeros_like(dvox))
            else:                                  # row r - 1's correction if that row is in the query (see above)
                lut = torch.full((N,), -1, dtype=torch.int64, device=dev)
                lut[q] = torch.arange(nq, device=dev)
                j1 = (q - 1).clamp_min(0)
                jq = lut[j1]
                okp = same(q - 1) & before(j1) & (jq >= 0)
                dprev = torch.where(okp[:, None], dvox[jq.clamp_min(0)].clamp(-1, 1), torch.zeros_like(dvox))
            spread = torch.nanmedian((vstack - med[:, None]).abs(), dim=1).values
            spread = torch.nan_to_num(spread / UNIT, nan=1.0).clamp(0, 4)   # in 0.09-deg units on both datasets
            smid = (0.5 * (tin_v + tout_v)).clamp_min(0.5)                # the decoded voxel's segment (not s_f)
            lat_f = torch.cat([frac, d_f.abs(), torch.log(smid)[:, None] / 4.0, dprev,
                               okp.double()[:, None], spread[:, None]], 1)
    else:
        raise ValueError(f"target {target!r}")
    if lateral and target != "voxseg":
        raise ValueError("lateral needs target voxseg")
    internal = None
    if return_internal:
        internal = dict(o=o, d=d, shat=shat, th_pred=th_pred)
        if target == "voxseg" and lateral:
            internal.update(o_f=o_f, d_f=d_f, spread=spread)
    out = dict(f_slot=f_slot.float(), f_glob=f_glob.float(), laser=laser_t, lrhat=lshat, lo=lo, hi=hi, n=N,
               ls_nb=ls_nb, ok=ok, nb=nb, th_err=wrap_pi(th_pred - torch.atan2(qt[:, 1], qt[:, 0])),
               slot_kind=tuple(int(k_) for k_ in kind))      # each slot's edge (HB-181's message groups)
    if hyp:
        out["ls_hyp"], out["ok_hyp"] = ls_hyp, ok_hyp
    if lateral:
        out["lat_cls"], out["lat_esc"], out["lat_f"] = lat_cls, lat_esc, lat_f.float()
    if ray_tol is not None and not return_internal:
        out["no_lateral"] = True                                 # the ray mode codes its lateral steps without the model
    if internal is not None:
        out["int"] = internal
        out["int"]["kind"] = list(kind)          # each slot's edge (0 same laser, o rows above, 100 next, 200 previous scan)
    return out
