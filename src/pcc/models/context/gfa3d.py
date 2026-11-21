"""GFA-3D: GLIC-style graph feature aggregation for sparse LiDAR occupancy coding.

Correspondence with GLIC (third_party/GLIC/glic_model/layers/graph_*.py):
  candidates     local window + global lattice      -> Cartesian kNN (Morton windows) + scan (column-major) windows
  selection      cosine similarity, per-node top-k_i -> same ("cos"); "dist" = plain kNN baseline (B)
  degree k_i     Sobel-RMS-proportional             -> pcc.graph.degree policies (uniform/feature/parent_bits/...)
  aggregation    cosine attention * learnable scale + CPB relative-position bias, then FFN
                 -> same on an edge list, bias from log-scaled Cartesian + spherical deltas

Graph construction runs under no_grad from decoder-known data (coordinates, sensor origin, features
that the decoder recomputes); aggregation uses CSR segment reductions (deterministic, no atomics).
The residual branches are zero-initialised, so an untrained GFA-3D is the identity and training starts
exactly from the ELiC function.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_scatter import segment_csr

from pcc.graph import degree as deg
from pcc.graph.neighbors import build_candidates


def _slog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log2(1.0 + x.abs())


def edge_geometry(coords, src, dst, sph=None, pad_sph: bool = False, fourier: int = 0) -> torch.Tensor:
    """(E, 4 [+3] [+6*fourier]) relative geometry of edge src -> dst (voxel units of the level).

    Layout: log-scaled Cartesian delta and distance (4) | spherical deltas (3; zeros if pad_sph and the sensor
    origin is unknown) | Fourier features sin/cos(pi * d / 2^j), j < fourier, of the integer Cartesian delta
    (HB-23: exact small offsets and their parities, which the log scaling compresses)."""
    d = (coords[src] - coords[dst]).float()
    feats = [_slog(d), torch.log2(1.0 + d.norm(dim=1, keepdim=True))]
    if sph is not None:
        rng, az, el = sph
        r = rng[dst]
        daz = torch.remainder(az[src] - az[dst] + math.pi, 2 * math.pi) - math.pi
        feats += [_slog(rng[src] - r)[:, None], _slog(daz * r)[:, None], _slog((el[src] - el[dst]) * r)[:, None]]
    elif pad_sph:
        feats.append(d.new_zeros(d.shape[0], 3))
    if fourier > 0:
        ang = d[:, :, None] * (math.pi / 2.0 ** torch.arange(fourier, device=d.device, dtype=d.dtype))
        feats += [torch.sin(ang).flatten(1), torch.cos(ang).flatten(1)]
    return torch.cat(feats, dim=1)


def _rank(score: torch.Tensor) -> torch.Tensor:
    """Per-row rank of each entry in descending order (stable: ties keep column order)."""
    N, M = score.shape
    _, order = torch.sort(score, dim=1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(M, device=score.device).expand(N, M).contiguous())
    return rank


def segment_softmax(logits: torch.Tensor, dst: torch.Tensor, indptr: torch.Tensor) -> torch.Tensor:
    """Softmax over the incoming edges of each node (edges sorted by dst; CSR indptr)."""
    mx = segment_csr(logits.detach(), indptr, reduce="max")
    ex = torch.exp(logits - mx[dst])
    den = segment_csr(ex, indptr, reduce="sum")
    return ex / den[dst].clamp_min(1e-12)


class GFA3D(nn.Module):
    def __init__(self, channels: int, heads: int = 4, k_mean: float = 12, select: str = "cos",
                 degree: str = "uniform", diff_scale: float = 1.5, k_min: int = 1,
                 k_local: int = 16, morton_window: int = 16, morton_shift: int = 1,
                 scan_window: int = 8, col_deg: float = 0.4, rpb_hidden: int = 32, rpb_spherical: bool = True,
                 rel_pos_value: bool = True, ffn_ratio: float = 2.0, use_checkpoint: bool = True,
                 share_graph: bool = True, use_local: bool = True, global_k: int = 0,
                 select_coarse: str | None = None, coarse_below: int = 0, geo_fourier: int = 0,
                 global_quota: int = 0, dist_weights=None, sph_weights=(1.0, 1.0, 1.0),
                 rope: str | None = None, rope_max: float = 1024.0, rope_base: float = 4.0):
        super().__init__()
        assert channels % heads == 0
        # cos       : GLIC - rank candidates by cosine similarity of the block input (raw features)
        # attn_topk : learned content-adaptive selection - rank by the module's own attention logits
        #             (learned q/k + geometry bias), i.e. GLIC's "choose by content" with a learned similarity
        # dist      : plain kNN (Cartesian candidates); dist_all: nearest among all candidates
        # anticos   : the opposite of GLIC - keep the *least* similar candidates (tests the redundancy hypothesis)
        # hybrid    : half of each node's quota by distance, the other half by cosine similarity among the rest
        # dist_sph  : nearest in spherical coordinates (dr, r*daz, r*del; weights sph_weights) - HB-40
        # dist_weights=(wx, wy, wz): anisotropic Cartesian distance for the geometric modes - HB-39
        assert select in ("cos", "attn_topk", "anticos", "hybrid", "dist", "dist_all", "dist_sph"), select
        assert degree in deg.POLICIES, degree
        # HB-07: levels with bitdepth < coarse_below use select_coarse (bitdepth b is the same voxel size for
        # every posQ). Both modes must share one candidate set: no "dist" (Cartesian-only) and no global lattice.
        if select_coarse is not None:
            assert select_coarse in ("cos", "attn_topk", "anticos", "hybrid", "dist_all", "dist_sph"), select_coarse
            assert select != "dist" and global_k == 0, "per-level selection needs one shared candidate set"
        self.select_coarse, self.coarse_below = select_coarse, int(coarse_below)
        self.geo_fourier = int(geo_fourier)
        # HB-37: global lattice candidates with their own quota - the local selection keeps its k_i, and the
        # global_quota most similar lattice nodes (cosine, GLIC's content selection) are added on top. Works with
        # any local selection (e.g. distance: "local geometry + global content"); 0 = shared budget (EXP-0020).
        self.dist_weights = None if dist_weights is None else tuple(float(w) for w in dist_weights)
        self.sph_weights = tuple(float(w) for w in sph_weights)
        # HB-47 (SPEM): multi-frequency spherical RoPE - q and k of every node are rotated by its azimuth and
        # elevation (frequencies rope_max / rope_base^f), so the content similarity depends on the relative angles.
        # Rotations keep the norms (GFA's cosine attention). Per head: d/4 frequencies for each angle.
        assert rope in (None, "sph"), rope
        self.rope = rope
        hd = channels // heads
        assert rope is None or hd % 4 == 0, "rope needs a head dimension divisible by 4"
        nf = hd // 4
        self.register_buffer("rope_freqs", torch.tensor([rope_max / rope_base ** f for f in range(nf)]),
                             persistent=False)
        self.global_quota = int(global_quota)
        if self.global_quota:
            assert global_k > 0 and select != "hybrid" and select_coarse is None, "global_quota needs global_k"
        self.C, self.H = channels, heads
        self.k_mean, self.select, self.degree = float(k_mean), select, degree
        self.diff_scale, self.k_min = float(diff_scale), int(k_min)
        # select="dist" is the plain kNN baseline: Cartesian candidates only
        self.cand_kw = dict(k_local=k_local, morton_window=morton_window, morton_shift=morton_shift,
                            scan_window=scan_window if select != "dist" else 0, col_deg=col_deg,
                            use_local=use_local or select == "dist",
                            global_k=global_k if (select == "cos" or global_quota) else 0)
        self.rpb_spherical = rpb_spherical
        self.use_checkpoint = use_checkpoint
        # GLIC builds the graph once per GFA block and reuses it in every layer; likewise the stage-2 module
        # of a level reuses the graph built (from stage-1 features) by the stage-1 module.
        self.share_graph = share_graph

        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.q = nn.Linear(channels, channels)
        self.kv = nn.Linear(channels, 2 * channels)
        self.proj = nn.Linear(channels, channels)
        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones(heads)))
        # Shared encoder of the edge geometry -> (a) relative-position bias of the attention logits (GLIC/Swin-v2
        # CPB) and (b) a positional term added to the messages (Point-Transformer style). (b) matters for geometry
        # coding: the content to transmit is *where* the neighbours are (e.g. mean elevation offset of same-ring
        # neighbours ~ the node's sub-voxel z), which a bias on the weights alone cannot carry.
        geo_dim = (7 if rpb_spherical else 4) + 6 * self.geo_fourier
        self.geo_mlp = nn.Sequential(nn.Linear(geo_dim, rpb_hidden), nn.ReLU(inplace=True))
        self.rpb = nn.Linear(rpb_hidden, heads, bias=False)
        self.rel_pos_value = rel_pos_value
        self.pos_v = nn.Linear(rpb_hidden, channels) if rel_pos_value else None
        hid = int(channels * ffn_ratio)
        self.ffn = nn.Sequential(nn.Linear(channels, hid), nn.GELU(), nn.Linear(hid, channels))
        for m in (self.proj, self.ffn[-1]):  # identity at initialisation
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.last_stats: dict = {}

    # ------------------------------------------------------------------ graph construction
    def select_for(self, level) -> str:
        if self.select_coarse is not None and level.bitdepth < self.coarse_below:
            return self.select_coarse
        return self.select

    def _edge_geometry(self, coords, src, dst, sph) -> torch.Tensor:
        return edge_geometry(coords, src, dst, sph if self.rpb_spherical else None, pad_sph=self.rpb_spherical,
                             fourier=self.geo_fourier)

    @torch.no_grad()
    def build_graph(self, x: torch.Tensor, level) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple | None]:
        key = ("cand",) + tuple(sorted(self.cand_kw.items()))
        if key not in level.cache:
            level.cache[key] = build_candidates(level.coords, level.origin(), **self.cand_kw)
        c = level.cache[key]
        cand, local, glob = c["cand"], c["local"], c["glob"]
        N, dev = x.shape[0], x.device
        sel = self.select_for(level)
        valid = cand >= 0
        if sel == "dist":
            valid = valid & local
        if glob is not None:  # shared global lattice: valid for every node except the lattice node itself
            valid_all = torch.cat([valid, glob[None, :] != torch.arange(N, device=dev)[:, None]], dim=1)
        else:
            valid_all = valid
        n_valid = valid_all.sum(1)
        sph = (c["rng"], c["az"], c["el"]) if "rng" in c else None

        c_cand, c_local = cand, local
        if self.degree in ("feature", "sparsity") and not bool(local.any()):
            # global-only graph (GLIC "GS" layer): the quota still comes from the node's local complexity,
            # as in GLIC where one Sobel map drives both the local and the global graph
            lk = ("cand_local16",)
            if lk not in level.cache:
                level.cache[lk] = build_candidates(level.coords, None, k_local=16, scan_window=0)
            c_cand, c_local = level.cache[lk]["cand"], level.cache[lk]["local"]
        cplx = deg.complexity(self.degree, x=x, cand=c_cand, local=c_local, coords=level.coords,
                              parent_bits=level.parent_bits, rng=c.get("rng"), q1_logits=level.cache.get("q1_logits"))
        k = deg.allocate(cplx, self.k_mean, n_valid, self.diff_scale, self.k_min)

        M1 = cand.shape[1]
        if self.global_quota and glob is not None:
            keep = self._keep_global_quota(x, cand, glob, valid, sel, level, sph, cplx)
            return (*self._edges(keep, cand, glob, local, N, M1, dev, level, sel), sph)
        if sel in ("cos", "anticos"):  # GLIC: rank candidates by cosine similarity of the block input
            score = self._cos_scores(x, cand, glob)
            if sel == "anticos":
                score = -score
        elif sel == "attn_topk":
            score = self._attn_scores(x, cand, level.coords, sph)
        else:  # geometric (dist, dist_all, dist_sph, and the geometric half of hybrid): closest first
            score = self._geo_scores(cand, level, sph, sel)
        neg = -float("inf")
        if sel == "hybrid":
            # half of the quota: nearest candidates; the other half: most similar among the remaining ones
            k_geo = (k + 1) // 2
            keep_geo = valid_all & (_rank(torch.where(valid_all, score, torch.full_like(score, neg))) < k_geo[:, None])
            rest = valid_all & ~keep_geo
            s_cos = self._cos_scores(x, cand, glob)
            r_cos = _rank(torch.where(rest, s_cos, torch.full_like(s_cos, neg)))
            keep = keep_geo | (rest & (r_cos < (k - k_geo)[:, None]))
        else:
            rank = _rank(torch.where(valid_all, score, torch.full_like(score, neg)))
            keep = valid_all & (rank < k[:, None])
        return (*self._edges(keep, cand, glob, local, N, M1, dev, level, sel), sph)

    @torch.no_grad()
    def _geo_scores(self, cand, level, sph, sel) -> torch.Tensor:
        """(N, M) closeness of each candidate (higher = closer): Cartesian (optionally anisotropic) or spherical."""
        if sel == "dist_sph" and sph is not None:
            rng, az, el = sph
            cj = cand.clamp_min(0)
            r = rng[:, None]
            dr = rng[cj] - r
            daz = (torch.remainder(az[cj] - az[:, None] + math.pi, 2 * math.pi) - math.pi) * r
            de = (el[cj] - el[:, None]) * r
            wr, wa, we = self.sph_weights
            return -(wr * dr.pow(2) + wa * daz.pow(2) + we * de.pow(2))
        dvec = level.coords[cand.clamp_min(0)].float() - level.coords[:, None, :].float()
        if self.dist_weights is None:
            return -dvec.pow(2).sum(-1)
        return -(dvec.pow(2) * torch.tensor(self.dist_weights, device=dvec.device)).sum(-1)

    @torch.no_grad()
    def _keep_global_quota(self, x, cand, glob, valid, sel, level, sph, cplx) -> torch.Tensor:
        """(N, M1 + G) edge mask: k_i local candidates by the level's selection + global_quota lattice nodes."""
        N, dev, neg = x.shape[0], x.device, -float("inf")
        k = deg.allocate(cplx, self.k_mean, valid.sum(1), self.diff_scale, self.k_min)
        if sel in ("cos", "anticos"):
            score = self._cos_scores(x, cand, None)
            score = -score if sel == "anticos" else score
        elif sel == "attn_topk":
            score = self._attn_scores(x, cand, level.coords, sph)
        else:
            score = self._geo_scores(cand, level, sph, sel)
        keep_l = valid & (_rank(torch.where(valid, score, torch.full_like(score, neg))) < k[:, None])
        vg = glob[None, :] != torch.arange(N, device=dev)[:, None]
        xn = F.normalize(x.float(), dim=1)
        s_g = xn @ xn[glob].T
        keep_g = vg & (_rank(torch.where(vg, s_g, torch.full_like(s_g, neg))) < self.global_quota)
        return torch.cat([keep_l, keep_g], dim=1)

    @torch.no_grad()
    def _edges(self, keep, cand, glob, local, N, M1, dev, level, sel):
        dst, col = keep.nonzero(as_tuple=True)          # row-major -> sorted by dst
        if glob is None:
            src = cand[dst, col]
        else:
            is_g = col >= M1
            src = torch.empty_like(col)
            src[~is_g] = cand[dst[~is_g], col[~is_g]]
            src[is_g] = glob[col[is_g] - M1]
            local = torch.cat([local, torch.zeros((N, glob.numel()), dtype=torch.bool, device=dev)], dim=1)
        counts = torch.bincount(dst, minlength=N)
        indptr = torch.zeros(N + 1, dtype=torch.long, device=dev)
        indptr[1:] = torch.cumsum(counts, 0)
        n_nonlocal = (keep & ~local).sum()
        self.last_stats = dict(bitdepth=level.bitdepth, select=sel, nodes=N, edges=int(dst.numel()),
                               mean_degree=float(dst.numel()) / max(N, 1),
                               degree_std=float(counts.float().std()) if N > 1 else 0.0,
                               nonlocal_edge_frac=float(n_nonlocal) / max(int(dst.numel()), 1))
        return src, dst, indptr

    @torch.no_grad()
    def _cos_scores(self, x, cand, glob) -> torch.Tensor:
        """(N, M) cosine similarity of the block input between each node and its candidates (+ global lattice)."""
        N, M1 = cand.shape
        xn = F.normalize(x.float(), dim=1)
        parts = []
        if M1 > 0:
            s_loc = torch.empty((N, M1), device=x.device)
            step = max(1024, (1 << 24) // max(1, M1 * x.shape[1]))  # ~64 MB per chunk regardless of M1
            for s in range(0, N, step):
                e = min(N, s + step)
                s_loc[s:e] = (xn[s:e, None, :] * xn[cand[s:e].clamp_min(0)]).sum(-1)
            parts.append(s_loc)
        if glob is not None:
            parts.append(xn @ xn[glob].T)  # one matmul: the lattice is shared by all nodes
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

    @torch.no_grad()
    def _attn_scores(self, x, cand, coords, sph) -> torch.Tensor:
        """(N, M) head-averaged attention logits of every candidate edge (same formula as _aggregate).

        Runs in fp32 with autocast disabled: under AMP, using the module's weights here (outside the
        checkpointed aggregation) would populate the autocast weight-cast cache and make the checkpoint
        recomputation differ from the original forward."""
        with torch.autocast("cuda", enabled=False):
            return self._attn_scores_fp32(x.float(), cand, coords, sph)

    def _attn_scores_fp32(self, x, cand, coords, sph) -> torch.Tensor:
        N, M = cand.shape
        H, C = self.H, self.C
        h = self.norm1(x)
        q = F.normalize(self.q(h).view(N, H, C // H).float(), dim=-1)
        k = F.normalize(self.kv(h).view(N, 2, H, C // H)[:, 0].float(), dim=-1)
        scale = torch.exp(torch.clamp(self.logit_scale, max=math.log(100.0))).float()
        score = torch.empty((N, M), device=x.device)
        hid = self.geo_mlp[0].out_features
        step = max(256, (1 << 22) // max(1, M * max(C, hid)))
        for s in range(0, N, step):
            e = min(N, s + step)
            cj = cand[s:e].clamp_min(0)
            dot = (q[s:e, None] * k[cj]).sum(-1)  # (n, M, H)
            rows = torch.arange(s, e, device=x.device)[:, None].expand(-1, M).reshape(-1)
            geo = self._edge_geometry(coords, cj.reshape(-1), rows, sph)
            bias = 16 * torch.sigmoid(self.rpb(self.geo_mlp(geo)).float()).view(e - s, M, H)
            score[s:e] = (dot * scale + bias).mean(-1)
        return score

    # ------------------------------------------------------------------ aggregation
    def _rotate(self, t: torch.Tensor, az: torch.Tensor, el: torch.Tensor) -> torch.Tensor:
        """RoPE on (N, H, d): pairs [0, d/2) rotated by azimuth * freqs, pairs [d/2, d) by elevation * freqs."""
        N, H, d = t.shape
        fr = self.rope_freqs.double()   # float64: angles reach ~3e3 rad, where float32 resolves only ~2e-4 rad
        ang = torch.cat([az.double()[:, None] * fr, el.double()[:, None] * fr], dim=1)   # (N, d/2)
        c, s_ = torch.cos(ang).to(t.dtype)[:, None, :], torch.sin(ang).to(t.dtype)[:, None, :]
        t1, t2 = t[..., 0::2], t[..., 1::2]
        out = torch.empty_like(t)
        out[..., 0::2] = t1 * c - t2 * s_
        out[..., 1::2] = t1 * s_ + t2 * c
        return out

    def _aggregate(self, x, src, dst, indptr, geo, ang=None):
        N, C, H = x.shape[0], self.C, self.H
        h = self.norm1(x)
        # normalise per node (N rows) instead of per edge (E rows): cosine logits become plain dot products
        q = F.normalize(self.q(h).view(N, H, C // H).float(), dim=-1)
        kv = self.kv(h).view(N, 2, H, C // H)
        k = F.normalize(kv[:, 0].float(), dim=-1)
        if ang is not None:   # HB-47: spherical RoPE (per node, before gathering the edges)
            q, k = self._rotate(q, *ang), self._rotate(k, *ang)
        v = kv[:, 1]
        scale = torch.exp(torch.clamp(self.logit_scale, max=math.log(100.0)))
        g = self.geo_mlp(geo)
        logits = (q[dst] * k[src]).sum(-1) * scale + 16 * torch.sigmoid(self.rpb(g).float())
        alpha = segment_softmax(logits, dst, indptr)
        msg = v[src].float()
        if self.pos_v is not None:
            msg = msg + self.pos_v(g).float().view(-1, H, C // H)
        out = segment_csr(alpha[..., None] * msg, indptr, reduce="sum").reshape(N, C)
        x = x + self.proj(out.to(x.dtype))
        return x + self.ffn(self.norm2(x))

    def forward(self, x: torch.Tensor, level) -> torch.Tensor:
        # every setting that changes the graph or the edge geometry is part of the key (modules at the same level
        # share a graph only when they would build the same one)
        gkey = ("graph", self.select_for(level), self.degree, self.k_mean, self.rpb_spherical) \
            + tuple(sorted(self.cand_kw.items())) + ((("fourier", self.geo_fourier),) if self.geo_fourier else ()) \
            + (("deg", self.diff_scale, self.k_min, self.global_quota, self.dist_weights, self.sph_weights),)
        if self.share_graph and gkey in level.cache:
            src, dst, indptr, geo, sph = level.cache[gkey]
        else:
            src, dst, indptr, sph = self.build_graph(x.detach(), level)
            # spherical deltas are zeros when the sensor origin is unknown (posq not given)
            geo = self._edge_geometry(level.coords, src, dst, sph)
            if self.share_graph:
                level.cache[gkey] = (src, dst, indptr, geo, sph)
        if dst.numel() == 0:
            return x
        ang = (sph[1].float(), sph[2].float()) if (self.rope is not None and sph is not None) else None
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._aggregate, x, src, dst, indptr, geo, ang, use_reentrant=False)
        return self._aggregate(x, src, dst, indptr, geo, ang)
