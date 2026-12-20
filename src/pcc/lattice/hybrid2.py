"""HB-205 + HB-206 (2026-12-20, ANA-0025 6): the per-sector hybrid's lattice part, second form (container HYB2).

The hybrid of HB-199 / HB-200 codes, per azimuth sector s, the returns of lasers < L_s by the lattice and the rest by
the octree. Its first form (HYB1) cut the lattice part from the file azimuths and re-based every row at its first
lattice return; the decoder never knew where the octree sectors were, so a row that stopped at a sector border and
started again after it paid one long step (an escape and hexadecimal digits, ~22 bits) and restarted its Kalman phase
from the stale observations before the gap (ANA-0025: half of the steps' border loss and ~80% of the context's).

Here the container sends the splits L_s (4 bits each, codes into SPLITS) and:
  * HB-206: the sectors come from each return's nominal azimuth th0_k + 0.09 deg x u (the header's dequantised start
    azimuth, the row not re-based), so both sides know every laser's octree units (sectors with L_s <= k): the steps
    are coded as counts of the laser's lattice units (the gap's units skipped), while the step coders' states (LAT2's
    beat, LAT3's references at absolute units) advance by the true steps; a step from a return with at most E_LEFT
    lattice units left before an octree unit has its own adaptive table (the crossings: 2.6 instead of ~5 bits). A row
    whose start unit is an octree unit sends its first lattice return as its index among the row's lattice units.
  * HB-205: at each restart (a row's first lattice return more than `gap` units after the row's start, or a return
    after a gap of more than `gap` units) the encoder sends the residual between the true phase (the raw point's firing
    azimuth minus 0.09 deg x its units) and the decoder's built-in prediction there, quantised with step D, as an
    adaptive bit-length symbol, its sign and its low bits (HB-175's form); the predicted azimuths of the restart and the
    next returns of its row (up to the Kalman window, 32) are the built-in filter with the stale observations replaced
    by one observation of the sent phase just before the restart (gain Pm / (Pm + D^2 / 12 + jitter^2) at the restart's
    own steady-state Pm) - scripts/analysis/hb205_anchor_firstpass.py's anchored_phase. They reach build_context as
    th_pred_ovr in the local arrays (the query rows only; install_hook).

Kept out of pcc.lattice.codec while the final round's jobs import it (2026-12-20): the steps here are Python (the C++
coders untouched; with no octree unit they write the same symbols as code_steps_py / code_steps_xl_py), and the hook
wraps codec.local_batch in the calling process only.
"""
from __future__ import annotations

import math
import struct
import time

import numpy as np
import torch

from pcc.lattice import codec
from pcc.lattice.context import UNIT, undo_motion
from pcc.lattice.model import OFF_MM, wrap_pi

SPLITS = [0, 8, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64]     # the container's 4-bit split codes (laser_split_sectors)
MAGIC = b"HYB2"
UMAX = 8191                     # units per row the skip maps cover (a turn is ~4,000)
WK = 32                         # build_context's Kalman window (azpred "kalman")
E_LEFT = 1                      # the steps' own tables where <= 1 lattice unit is left before an octree unit (2026-12-20:
                                # 13 dev frames, -35 / -60 bits per frame at posQ 32 / 64 against none; 0 / 2 / 3 / 5 less)
QK = (0.05e-3) ** 2
JIT = (0.02e-3) ** 2
HALF = None


def _half():
    global HALF
    if HALF is None:
        HALF = codec.cdf_from_probs(torch.full((1, 2), 0.5, dtype=torch.float64))
    return HALF


# ------------------------------------------------------------------------------------------- sectors and skip maps
def nominal_sector(nom, n_sec: int) -> np.ndarray:
    """The sector of nominal azimuths (rad, any turn): n_sec equal sectors from -pi (as the file bins of
    laser_split_sectors.az_bin)."""
    th = np.mod(np.asarray(nom, dtype=np.float64) + np.pi, 2 * np.pi)
    return np.clip(np.floor(th / (2 * np.pi) * n_sec).astype(np.int64), 0, n_sec - 1)


class SkipMap:
    """Per laser k, its lattice units: the units u in [0, umax] whose nominal azimuth th0_k + UNIT u lies in a sector
    with L_s > k. pos[k]: those units in order; C[k][u]: how many of them are <= u."""

    def __init__(self, th0: np.ndarray, Ls, n_sec: int, umax: int = UMAX):
        Ls = np.asarray(Ls, dtype=np.int64)
        uu = np.arange(umax + 1, dtype=np.float64)
        self.umax = umax
        self.pos, self.C, self.lat, self.nxt = [], [], [], []
        for k in range(len(th0)):
            lat = Ls[nominal_sector(float(th0[k]) + UNIT * uu, n_sec)] > k
            self.lat.append(lat)
            self.pos.append(np.nonzero(lat)[0].astype(np.int64))
            self.C.append(np.cumsum(lat).astype(np.int64))
            sk_ = np.nonzero(~lat)[0]                     # nxt[v]: the first octree unit >= v (umax + 1 if none)
            if len(sk_):
                j = np.searchsorted(sk_, np.arange(umax + 2))
                self.nxt.append(np.where(j < len(sk_), sk_[np.minimum(j, len(sk_) - 1)], umax + 1).astype(np.int64))
            else:
                self.nxt.append(np.full(umax + 2, umax + 1, dtype=np.int64))

    def left(self, k: int, u: int) -> int:
        """The lattice units after u before laser k's next octree unit."""
        return int(self.nxt[k][u + 1]) - (u + 1)


def uint_bits(v: int) -> float:
    """codec.code_uint's length: (digits - 1) uniform in 16, then 4 bits per hexadecimal digit."""
    return 4.0 + 4.0 * max(1, math.ceil(math.log2(v + 1) / 4))


# ------------------------------------------------------------------------------------------------- the steps
def code_steps_skip(cd, u_list, counts, a0, sk: SkipMap | None, lat3: bool, u0s=None, R: int = 6, E: int = -1):
    """The step classes of codec.code_steps_py (lat3 False) / code_steps_xl_py (lat3 True), each step coded as the count
    of the laser's lattice units it advances (sk None: all units, the same symbols as those coders). cd: an Enc / Dec,
    or None for the code length only (returns it). u_list: the encoder's units (None: decode, with u0s the rows' first
    units). The coders' states use the true steps. E >= 0: where at most E lattice units are left before the laser's
    next octree unit (decodable), the step's own adaptive table per left count (the steps over an octree range)."""
    cnt_l = np.ones((16, 16, 16), dtype=np.int64)
    cnt_x = np.ones((23, 5, 16), dtype=np.int64)
    cnt_e = np.ones((max(E, 0) + 1, 16), dtype=np.int64)
    evs: list[np.ndarray] = []
    out = []
    bits = 0.0
    enc = u_list is not None
    for k, n_k in enumerate(counts):
        u = np.zeros(n_k, dtype=np.int64)
        if n_k == 0:
            evs.append(np.zeros(0, dtype=np.int64))
            out.append(u)
            continue
        u[0] = int(u_list[k][0]) if enc else int(u0s[k])
        uk = np.asarray(u_list[k], dtype=np.int64) if enc else None
        Ck = sk.C[k] if sk is not None else None
        Pk = sk.pos[k] if sk is not None else None
        refs = [codec._Aligner(evs[k - r]) for r in range(1, R + 1) if k - r >= 0 and len(evs[k - r]) > 3] if lat3 else []
        A: list[int] = []
        since, period, pos, last_odd = 0, 0, 0, None
        for j in range(1, n_k):
            here = a0[k] + int(u[j - 1])
            best, bkey = None, None
            for al in refs:
                if al.pred is not None:
                    key = (sum(al.hits[-8:]), al.conf())
                    if bkey is None or key > bkey:
                        best, bkey = al, key
            e = sk.left(k, int(u[j - 1])) if (sk is not None and E >= 0) else E + 1
            if e <= E:
                c = cnt_e[e]
            elif best is not None and best.conf() >= 2:
                c = cnt_x[int(np.clip(best.pred - here, -2, 20)) + 2, best.conf()]
            else:
                c = cnt_l[min(since, 15), period]
            m_true = None
            if enc:
                m_true = int(Ck[uk[j]] - Ck[uk[j - 1]]) if Ck is not None else int(uk[j] - uk[j - 1])
                assert m_true >= 1, "code_steps_skip: a return on an octree unit, or units not increasing"
            if cd is None:
                s = min(m_true, 16) - 1
                bits += codec._sym_bits(c, s) + (uint_bits(m_true - 16) if s == 15 else 0.0)
                m_j = m_true
            else:
                s_true = None if m_true is None else torch.tensor([min(m_true, 16) - 1])
                s = int(cd.code(codec.cdf_from_counts(c), s_true, "steps")[0])
                if s == 15:
                    v = None if m_true is None else torch.tensor([m_true - 16])
                    m_j = 16 + int(codec.code_uint(cd, v, 1, "steps")[0])
                else:
                    m_j = s + 1
            c[s] += 24
            if c.sum() > 60000:
                np.maximum(c // 2, 1, out=c)
            u[j] = int(Pk[Ck[u[j - 1]] - 1 + m_j]) if Pk is not None else int(u[j - 1]) + m_j
            if enc:
                assert u[j] == uk[j]
            n_j = int(u[j] - u[j - 1])
            pos += n_j
            if n_j % 2 == 1:
                if last_odd is not None:
                    period = min(pos - last_odd, 15)
                last_odd, since = pos, 0
                A.append(a0[k] + (int(u[j]) if n_j == 1 else int(u[j - 1]) + 1))
                for al in refs:
                    al.update(A)
            else:
                since += n_j
        evs.append(np.asarray(A, dtype=np.int64))
        out.append(u)
    return bits if cd is None else out


def code_u0(cd, sk: SkipMap, counts, u0_true=None) -> list[int]:
    """The first unit of every laser's lattice part: 0 where the row's start unit is a lattice unit (nothing sent);
    else its index among the laser's lattice units (an adaptive 16-symbol model, 15 = escape + code_uint)."""
    cnt = np.ones(16, dtype=np.int64)
    out = []
    for k, n_k in enumerate(counts):
        if n_k == 0:
            out.append(0)
            continue
        if sk.lat[k][0]:
            if u0_true is not None:
                assert int(u0_true[k]) == 0, "code_u0: the row's start unit is a lattice unit but its first return is not kept"
            out.append(0)
            continue
        v = None if u0_true is None else int(sk.C[k][int(u0_true[k])]) - 1
        s = int(cd.code(codec.cdf_from_counts(cnt), None if v is None else torch.tensor([min(v, 15)]), "steps")[0])
        cnt[s] += 24
        if cnt.sum() > 60000:
            np.maximum(cnt // 2, 1, out=cnt)
        if s == 15:
            s = 15 + int(codec.code_uint(cd, None if v is None else torch.tensor([v - 15]), 1, "steps")[0])
        out.append(int(sk.pos[k][s]))
        if u0_true is not None:
            assert out[-1] == int(u0_true[k])
    return out


# ---------------------------------------------------------------------------------------------- phase anchors
def _phase_obs(st, g: np.ndarray):
    """Decoded returns' phase observations (firing azimuth - UNIT u) and steady-state gains / prior variances, as
    build_context (azpred kalman)."""
    m = torch.from_numpy(np.broadcast_to(st.m, (len(g), 6)).copy())
    qd = undo_motion(m, torch.from_numpy(st.cen(st.vt_flat[g])))
    Rk = JIT + (st.posq / 1000.0 / math.sqrt(12.0) / qd.norm(dim=1).clamp_min(0.5)) ** 2
    Pm = 0.5 * (QK + torch.sqrt(QK * QK + 4.0 * QK * Rk))
    Kg = Pm / (Pm + Rk)
    off = st.thd_flat[g] - UNIT * st.u_flat[g]
    return off, Kg.numpy(), Pm.numpy()


class Anchors:
    """HB-205: the restarts' sent phases and the anchored predictions (ovr_flat: th_pred per flat index, NaN = the
    built-in one). p_raw (encoder): the kept returns' raw points, laser by laser (the flat order)."""

    def __init__(self, cd, st, D: float, gap: float, p_raw: np.ndarray | None = None):
        self.cd, self.D, self.gap = cd, float(D), float(gap)
        N = int(st.off[-1])
        self.ovr_flat = np.full(N, np.nan)
        self.done = np.zeros(N, dtype=bool)
        self.restart = self.span = self.sec = None              # set at the first wavefront step (_spans)
        self.N = N
        self.phi: dict = {}
        self.cnt = np.ones(16, dtype=np.int64)
        self.p_raw = p_raw
        self.syms: list[int] = []

    def _spans(self, st):
        """The restarts and their spans, once the codec has cut the tiles (code_geometry's set_sectors): untiled, a
        row's first lattice return more than `gap` units after its start and every return after a gap of more than
        `gap` units; with tiles (chains = laser x sector) only the latter within a chain (a chain's head keeps the
        nominal azimuth, as the tiled codec). A span: the restart and the next returns of its chain, up to WK, until
        the next restart."""
        N = self.N
        self.restart = np.zeros(N, dtype=bool)
        self.span = np.full(N, -1, dtype=np.int64)
        tiles = st.sec is not None
        assert not st.stagger, "hybrid2 anchors: not with stagger (HB-179)"
        self.sec = st.sec_flat if tiles else np.zeros(N, dtype=np.int64)
        for k in range(st.K):
            u = st.u[k]
            if not len(u):
                continue
            o = int(st.off[k])
            s_ = self.sec[o:o + len(u)]
            jump = np.r_[False, np.diff(u) > self.gap]
            if tiles:
                r = jump & np.r_[False, s_[1:] == s_[:-1]]
            else:
                r = jump | np.r_[u[0] > self.gap, np.zeros(len(u) - 1, dtype=bool)]
            self.restart[o:o + len(u)] = r
            for i in np.nonzero(r)[0].tolist():
                for e in range(i, min(i + WK, len(u))):
                    if e > i and (r[e] or s_[e] != s_[i]):
                        break
                    self.span[o + e] = o + i

    def _true_phase(self, st, g: int) -> float:
        pt = torch.from_numpy(np.asarray(self.p_raw[g], dtype=np.float64)[None])
        m = torch.from_numpy(np.asarray(st.m, dtype=np.float64)[None])
        q = undo_motion(m, pt)
        nom = float(st.nom_flat[g])
        th = torch.atan2(q[:, 1], q[:, 0])
        if st.h_flat is not None:
            h = torch.tensor([float(st.h_flat[g])], dtype=torch.float64)
            th = th - torch.atan2(h, torch.sqrt((q[:, 0] ** 2 + q[:, 1] ** 2 - h * h).clamp_min(1e-6)))
        thd = nom + float(wrap_pi(th - nom)[0])
        return thd - UNIT * float(st.u_flat[g])

    def _builtin(self, st, k: int, i: int) -> float:
        """The built-in phase prediction at return i of laser k (its previous <= WK decoded returns; the nominal start
        azimuth without one)."""
        o = int(st.off[k])
        j0 = i
        while j0 > max(0, i - WK) and self.sec[o + j0 - 1] == self.sec[o + i]:     # the chain's previous returns
            j0 -= 1
        if j0 == i:
            return float(st.th0[k])                                                   # nominal: th0 + UNIT u - UNIT u
        g = np.arange(o + j0, o + i)
        off, Kg, _ = _phase_obs(st, g)
        # weight of j: K_j prod_{l > j} (1 - K_l) over the window
        tail = np.concatenate([np.cumprod((1.0 - Kg)[::-1])[::-1][1:], [1.0]])
        w = Kg * tail
        return float(np.sum(w * off) / np.sum(w))

    def _code_sym(self, r: int | None) -> int:
        cd = self.cd
        ar = None if r is None else abs(r)
        bl = None if r is None else min(int(ar).bit_length(), 15)
        bl = int(cd.code(codec.cdf_from_counts(self.cnt), None if bl is None else torch.tensor([bl]), "anchor")[0])
        self.cnt[bl] += 24
        if self.cnt.sum() > 60000:
            np.maximum(self.cnt // 2, 1, out=self.cnt)
        if bl == 0:
            return 0
        sg = int(cd.code(_half(), None if r is None else torch.tensor([int(r < 0)]), "anchor")[0])
        if bl == 15:
            mg = int(codec.code_uint(cd, None if ar is None else torch.tensor([ar]), 1, "anchor")[0])
        else:
            low = None if ar is None else ar - (1 << (bl - 1))
            mg_low = 0
            for b_ in range(bl - 1):
                bit = None if low is None else torch.tensor([(low >> b_) & 1])
                mg_low |= int(cd.code(_half(), bit, "anchor")[0]) << b_
            mg = (1 << (bl - 1)) + mg_low
        return -mg if sg else mg

    def prepare(self, st, targets):
        """Before a wavefront step's symbols: the restarts among the targets send their phases (in target order), and
        every target in a restart's span gets its anchored prediction."""
        if self.restart is None:
            self._spans(st)
        for k, i in targets:
            g = int(st.off[k]) + int(i)
            if self.done[g]:
                continue
            self.done[g] = True
            if self.restart[g]:
                ph0 = self._builtin(st, k, int(i))
                r = None
                if self.p_raw is not None:
                    r = int(np.round(float(wrap_pi(torch.tensor(self._true_phase(st, g) - ph0))) / self.D))
                sym = self._code_sym(r)
                self.syms.append(sym)
                self.phi[g] = ph0 + sym * self.D
            a = int(self.span[g])
            if a < 0:
                continue
            if g == a:
                est = self.phi[a]
            else:
                ga = np.arange(a, g)
                off, Kg, Pm = _phase_obs(st, ga)
                Ka = Pm[0] / (Pm[0] + self.D * self.D / 12.0 + JIT)
                tail = np.concatenate([np.cumprod((1.0 - Kg)[::-1])[::-1][1:], [1.0]])     # prod_{l > j} (1 - K_l)
                w = Kg * tail
                wa = Ka * float(np.prod(1.0 - Kg))
                est = (float(np.sum(w * off)) + wa * self.phi[a]) / (float(np.sum(w)) + wa)
            self.ovr_flat[g] = est + UNIT * float(st.u_flat[g])


_ORIG_LOCAL_BATCH = None


def install_hook():
    """Wrap codec.local_batch (this process only): with st.anc set, the anchors are coded before each wavefront step's
    symbols and every local row carries its predicted azimuth override (NaN: the built-in one)."""
    global _ORIG_LOCAL_BATCH
    if _ORIG_LOCAL_BATCH is not None:
        return
    _ORIG_LOCAL_BATCH = codec.local_batch

    def hooked(st, targets, rows, hist=codec.HIST, target_decoded=False, with_ids=False):
        b, tpos, (lr, li) = _ORIG_LOCAL_BATCH(st, targets, rows, hist, target_decoded=target_decoded, with_ids=True)
        anc = getattr(st, "anc", None)
        if anc is not None:
            if not target_decoded:
                anc.prepare(st, targets)
            b["th_pred_ovr"] = torch.from_numpy(anc.ovr_flat[st.off[lr] + li])
        return (b, tpos, (lr, li)) if with_ids else (b, tpos)

    codec.local_batch = hooked


class HybState(codec.FrameState):
    """FrameState for rows that may start at u0 > 0 (the lattice part of a row that starts in an octree sector): a
    row's first return is estimated at its nominal azimuth (th0 + UNIT u0; the codec's th0 assumes u0 = 0)."""

    anc = None

    def est_azimuth(self, k: int, i: int) -> float:
        if i == 0 and not np.isfinite(self.head_off_flat[int(self.off[k])]):
            return float(self.nom[k][0])
        return super().est_azimuth(k, i)

    def est_azimuth_vec(self, tk: np.ndarray, ti: np.ndarray) -> np.ndarray:
        out = super().est_azimuth_vec(tk, ti)
        g = self.off[tk] + ti
        first = (ti == 0) & ~np.isfinite(self.head_off_flat[g])
        out[first] = self.nom_flat[g[first]]
        return out


# ------------------------------------------------------------------------------------------------ entry points
def lattice_keep(b: dict, side_all: dict, n_sec: int, Ls) -> np.ndarray:
    """The lattice part (returns of b): laser < L_s of the sector of the return's nominal azimuth (the header's
    dequantised start azimuth of its laser + UNIT u)."""
    th0 = np.asarray(side_all["th0"], dtype=np.float64)
    a, c = np.asarray(side_all["a"], dtype=np.float64), np.asarray(side_all["c"], dtype=np.float64)
    ka, kc = codec.side_scales(a, c)
    th0d = codec.quant_side(th0, a, c, ka, kc)[0].astype(np.float64) * codec.Q_TH0
    laser = b["laser"].numpy()
    u = b["u"].numpy().astype(np.int64)
    return laser < np.asarray(Ls, dtype=np.int64)[nominal_sector(th0d[laser] + UNIT * u, n_sec)]


def encode_part(model, kw: dict, b: dict, posq: float, side_all: dict, n_sec: int, Ls, fb=None, device=None,
                D: float | None = 1e-3, gap: float = 128.0, lead: int | None = None, skip: bool = True,
                free: bool = False):
    """The lattice part's stream of the whole frame b (LatticeFrames, the rows' units from their first returns):
    -> (stream, keep, stats). skip False: the steps over every unit (HB-206 off, the nominal sectors kept). free: the
    encoder's choices (HB-144, same decoder). Inter (kw temporal): the previous scan and the relative pose as in
    codec.encode. Tiles (kw sectors / bands): the anchors' spans stay in their chains (Anchors._spans)."""
    torch.set_num_threads(1)
    install_hook()
    assert not kw.get("units") and not kw.get("head_offsets") and not kw.get("temporal_render")
    t0 = time.perf_counter()
    p = b["p"].numpy()
    laser = b["laser"].numpy()
    u_all = b["u"].numpy().astype(np.int64)
    K = int(len(side_all["a"]))
    th0, a, c = (np.asarray(side_all[k_], dtype=np.float64).copy() for k_ in ("th0", "a", "c"))
    m = b["m"].numpy()[0]
    ka, kc = codec.side_scales(a, c)
    codes = codec.quant_side(th0, a, c, ka, kc)
    th0d = codes[0].astype(np.float64) * codec.Q_TH0
    keep = laser < np.asarray(Ls, dtype=np.int64)[nominal_sector(th0d[laser] + UNIT * u_all, n_sec)]
    idx = [np.where((laser == k) & keep)[0] for k in range(K)]
    counts = [len(ix) for ix in idx]
    u_list = [u_all[ix] for ix in idx]
    assert max([int(u[-1]) for u in u_list if len(u)] + [0]) <= UMAX
    st = HybState(posq, counts, *codes, m, u_list, lead=lead, side_scale=(ka, kc), h_off=float(kw.get("h_off", 0.0)))
    sk = SkipMap(th0d, Ls, n_sec)
    a0 = codec.start_units(codes[0])
    cd = codec.Enc()
    code_u0(cd, sk, counts, [int(u[0]) if len(u) else 0 for u in u_list])
    skm = sk if skip else None
    b2 = code_steps_skip(None, u_list, counts, a0, skm, False, E=E_LEFT)
    b3 = code_steps_skip(None, u_list, counts, a0, skm, True, E=E_LEFT)
    lat3 = b3 < b2
    code_steps_skip(cd, u_list, counts, a0, skm, lat3, E=E_LEFT)
    stats: dict = {"progress": None}
    pose_b = b""
    if kw.get("temporal"):                     # inter: the previous scan at this posQ and the relative pose
        assert "pp" in b and "T" in b, "inter: the batch needs the previous scan (pp) and the relative pose (T)"
        pose_b, Tq = codec.pose_side(b["T"].numpy()[0])
        pp = b["pp"].numpy()
        pv = np.round((pp * 1000.0 + OFF_MM) / posq).astype(np.int64) if len(pp) else np.zeros((0, 3), dtype=np.int64)
        st.prev_pre = codec.prev_scan_state(st, pv, Tq, dedup=bool(kw.get("prev_dedup")))
    if D:
        st.anc = Anchors(cd, st, D, gap, p_raw=np.concatenate([p[ix] for ix in idx]) if sum(counts) else np.zeros((0, 3)))
    codec.code_geometry(cd, model, kw, st, [p[ix] for ix in idx], stats, fb, free=free, device=device)
    payload = cd.finish()
    head = codec.header_bytes(st, b"LAT3" if lat3 else b"LAT2", table=codec.hdr_table_id(kw.get("hdr_table"))) + pose_b
    stream = head + struct.pack("<I", len(payload)) + payload
    stats.update(bytes=len(stream), header_bytes=len(head) + 4, payload_bytes=len(payload), n=int(sum(counts)),
                 lat3=lat3, steps_lat2_bits=b2, steps_lat3_bits=b3, est_bits=dict(cd.bits),
                 restarts=int(st.anc.restart.sum()) if (D and st.anc.restart is not None) else 0,
                 anchors=list(st.anc.syms) if D else [],
                 ovr=st.anc.ovr_flat.copy() if D else None, enc_s=time.perf_counter() - t0)
    return stream, keep, stats


def decode_part(model, kw: dict, stream: bytes, n_sec: int, Ls, fb=None, device=None, D: float | None = 1e-3,
                gap: float = 128.0, lead: int | None = None, skip: bool = True, prev_vox: np.ndarray | None = None):
    """-> the lattice part's voxels (laser by laser, as codec.decode) and statistics (the decoded side information).
    prev_vox (inter): the previous scan as the caller decoded it."""
    torch.set_num_threads(1)
    install_hook()
    t0 = time.perf_counter()
    assert stream[:4] in (b"LAT2", b"LAT3")
    lat3 = stream[:4] == b"LAT3"
    posq, K = struct.unpack_from("<HB", stream, 4)
    off = 7
    if K & 0x80:
        K &= 0x7F
        tid = stream[off]
        counts, arrs, off = codec.read_compact_side(stream, off + 1, K, tid)
    else:
        counts = list(struct.unpack_from(f"<{K}H", stream, off))
        off += 2 * K
        arrs = []
        for _ in range(3):
            arrs.append(np.frombuffer(stream, dtype="<i2", count=K, offset=off).astype(np.int16))
            off += 2 * K
    (sc_,) = struct.unpack_from("<B", stream, off)
    off += 1
    m = np.frombuffer(stream, dtype=np.float32, count=6, offset=off).astype(np.float64)
    off += 24
    Tq = None
    if kw.get("temporal"):                     # inter: the relative pose after the header
        Tq = codec.pose_from_side(np.frombuffer(stream, dtype=np.float32, count=6, offset=off))
        off += 24
    (n_pay,) = struct.unpack_from("<I", stream, off)
    off += 4
    cd = codec.Dec(stream[off:off + n_pay])
    th0d = np.asarray(arrs[0], dtype=np.int16).astype(np.float64) * codec.Q_TH0
    sk = SkipMap(th0d, Ls, n_sec)
    u0 = code_u0(cd, sk, counts, None)
    u_list = code_steps_skip(cd, None, counts, codec.start_units(arrs[0]), sk if skip else None, lat3, u0s=u0,
                             E=E_LEFT)
    st = HybState(posq, counts, arrs[0], arrs[1], arrs[2], m, u_list, lead=lead, side_scale=(sc_ & 15, sc_ >> 4),
                  h_off=float(kw.get("h_off", 0.0)))
    if Tq is not None:
        st.prev_pre = codec.prev_scan_state(st, prev_vox, Tq, dedup=bool(kw.get("prev_dedup")))
    if D:
        st.anc = Anchors(cd, st, D, gap)
    stats: dict = {"progress": None}
    codec.code_geometry(cd, model, kw, st, None, stats, fb, device=device)
    vox = np.concatenate([st.vt[k] for k in range(K)])
    stats["dec_s"] = time.perf_counter() - t0
    stats["side"] = dict(K=K, n=st.n.copy(), th0=st.th0.copy(), a=st.a.copy(), c=st.c.copy(), m=st.m.copy())
    stats["anchors"] = list(st.anc.syms) if D else []
    return vox, stats


def pack(n_sec: int, Ls, flags: int, s_lat: bytes, s_oct: bytes) -> bytes:
    """HYB2: magic, n_sec, flags (bit 0: anchors D = 1 mrad, gap 128; bit 1: steps over every unit), the splits as
    4-bit codes into SPLITS (two per byte), the lattice stream's length, the lattice stream, the octree stream."""
    codes = [SPLITS.index(int(x)) for x in Ls] + [0] * (n_sec % 2)
    nib = bytes(codes[i] | (codes[i + 1] << 4) for i in range(0, len(codes), 2))
    return MAGIC + struct.pack("<BB", n_sec, flags) + nib + struct.pack("<I", len(s_lat)) + s_lat + s_oct


def unpack(stream: bytes):
    """-> n_sec, Ls, flags, the lattice stream, the octree stream."""
    assert stream[:4] == MAGIC
    n_sec, flags = struct.unpack_from("<BB", stream, 4)
    nb = (n_sec + 1) // 2
    raw = stream[6:6 + nb]
    codes = [x for byte in raw for x in (byte & 15, byte >> 4)][:n_sec]
    (n_lat,) = struct.unpack_from("<I", stream, 6 + nb)
    o = 10 + nb
    return n_sec, [SPLITS[c] for c in codes], flags, stream[o:o + n_lat], stream[o + n_lat:]
