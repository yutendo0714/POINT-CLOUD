"""ELiC (Kim et al., CVPR 2026) re-implemented on top of the vendored upstream layers.

Differences from upstream `model.py` (behaviour with no context modules is identical):
  * optional context modules (e.g. GFA-3D) before the stage-1 and stage-2 predictions of every core,
    enabled for bit-depth levels >= ``ctx_min_bitdepth``; they receive a ``LevelInfo`` with everything
    the decoder also knows at that point (coordinates, bit depth, sensor origin, parent coding cost);
  * per-node bits are returned (``return_details=True``) for diagnostics;
  * optional node-group split of the coding stages (``node_split``, EXP-0130-, ADR-0011): at fine levels every
    stage is coded in two sub-stages, Q1(A) -> Q1(B) -> Q2(A) -> Q2(B), and group B also sees group A's symbols;
  * parameter names are unchanged, so official checkpoints load with ``load_official_checkpoint``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchsparse.nn as spnn
from torchsparse import SparseTensor

from . import morton as mt
from .layers import LocalFeatureNet, OccGroupPredNet, OccGroupPriorNet, ResNetV1

SENSOR_OFFSET_MM = 131072  # upstream adds 2^17 mm so that all coordinates are non-negative


@dataclass
class LevelInfo:
    """Decoder-known information about one hierarchy level (all tensors on the model device)."""

    coords: torch.Tensor            # (N, 3) int32 voxel coordinates at this level, Morton order
    bitdepth: int                   # b: bit depth of this level's coordinates
    total_bitdepth: int             # B: bit depth of the finest level of the frame
    posq: float | None              # quantisation step of the finest level in mm (None if unknown)
    parent_bits: torch.Tensor | None = None  # (N,) bits spent on each node's parent occupancy code
    cache: dict = field(default_factory=dict)  # per-level cache shared by context modules (e.g. candidates)

    @property
    def scale(self) -> int:
        """Finest-level voxels per voxel edge at this level (2^(B-b))."""
        return 1 << (self.total_bitdepth - self.bitdepth)

    @property
    def voxel_mm(self) -> float:
        return float("nan") if self.posq is None else self.posq * self.scale

    def origin(self) -> torch.Tensor | None:
        """Sensor origin in this level's voxel units (float, shape (3,)), or None if posq is unknown."""
        if self.posq is None:
            return None
        o = SENSOR_OFFSET_MM / self.posq / self.scale
        return torch.full((3,), o, dtype=torch.float32, device=self.coords.device)


def node_bits(logits: torch.Tensor, symbols: torch.Tensor) -> torch.Tensor:
    """Per-node code length in bits, computed exactly as upstream (softmax, +1e-10, clamp [0, 50])."""
    p = F.softmax(logits, dim=-1).gather(1, symbols.view(-1, 1).long()).squeeze(1)
    return torch.clamp(-1.0 * torch.log2(p + 1e-10), 0, 50)


def _like(x: SparseTensor, feats: torch.Tensor) -> SparseTensor:
    """New tensor on x's coordinates (sharing its kernel-map caches) with other features."""
    y = SparseTensor(coords=x.coords, feats=feats, stride=x.stride, spatial_range=x.spatial_range)
    y._caches = x._caches
    return y


# EXP-0130- (G07 / G08 of the 2026-12-06 proposal, ADR-0011): node-group split of the coding stages. At bit depths
# >= node_split.min_bitdepth the nodes of a level are split into groups A and B by a rule on decoded information,
# and each stage is coded in two sub-stages: Q1(A) -> Q1(B) -> Q2(A) -> Q2(B). Group B's prediction of a stage also
# sees group A's symbols of that stage (decoded just before). Every sub-stage still sees everything the unsplit
# stage saw (Q2(A) sees all of Q1), so the split only adds context; the price is two more sequential steps.
#   morton : alternate along ELiC's Morton order of the level (a 2-colouring of the serialised node path: the
#            nodes just before / after a B node in the sequence, usually its nearest neighbours, are in A)
#   checker: 3D checkerboard of the level's voxel grid (x + y + z odd = B; the fixed grid split of EHEM-style
#            grouped context models)
#   random : pseudo-random split from a hash of the coordinates (decoder-reproducible control)
SPLIT_RULES = ("morton", "checker", "random")


def split_groups(coords: torch.Tensor, rule: str) -> torch.Tensor:
    """(N,) bool, True = group B (coded second). coords: (N, 3) int coordinates of one level, Morton order."""
    if rule == "morton":
        return torch.arange(coords.shape[0], device=coords.device) % 2 == 1
    if rule == "checker":
        return coords.long().sum(dim=1) % 2 == 1
    if rule == "random":
        c = coords.long()
        h = ((c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791)) & 0xFFFFFFFF
        h = (h * 0x45D9F3B) & 0xFFFFFFFF
        return (h >> 15) & 1 == 1
    raise ValueError(f"node_split rule {rule!r}; choose from {SPLIT_RULES}")


class SplitCarrier(nn.Module):
    """x + conv1(relu(conv0(x))), conv1 zero-initialised: the identity at init (no final ReLU, unlike ResNetV1)."""

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.conv0 = spnn.Conv3d(channels, channels, kernel_size)
        self.conv1 = spnn.Conv3d(channels, channels, kernel_size)
        self.relu = spnn.ReLU(True)
        nn.init.zeros_(self.conv1.kernel)

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = self.conv1(self.relu(self.conv0(x)))
        return _like(x, x.feats + h.feats)


class NodeSplitHead(nn.Module):
    """Sub-stage B of one stage: (features of the stage, group A's decoded symbols) -> logits for group B.

    Group A's symbols enter as a 17-way embedding (16 symbols + "not decoded yet" for group B), a residual sparse
    conv block and optional context modules (e.g. a Morton window GFA) carry them to the B nodes, and a head of the
    stage's shape (initialised as a copy of the stage's own head) predicts. Embedding and conv block start at zero,
    so an untrained split model codes exactly like the unsplit one. inject=False (capacity control): the same path
    without A's symbols.
    """

    def __init__(self, channels: int, kernel_size: int, ctx: nn.Module | None = None):
        super().__init__()
        self.emb = nn.Embedding(17, channels)
        nn.init.zeros_(self.emb.weight)
        self.carrier = SplitCarrier(channels, kernel_size)
        self.ctx = ctx
        self.pred = OccGroupPredNet(channels)

    def forward(self, x: SparseTensor, sym: torch.Tensor, mask: torch.Tensor, inject: bool, level) -> torch.Tensor:
        sym = sym.long()
        inj = torch.where(mask, torch.full_like(sym, 16), sym) if inject else torch.full_like(sym, 16)
        y = self.carrier(_like(x, x.feats + self.emb(inj)))
        f = y.feats
        if self.ctx is not None and level is not None:
            f = self.ctx(f, level)
        return self.pred(f)


class ELiCCore(nn.Module):
    """One coding network of the Bag-of-Encoders (upstream ``ELiCv1_Core``) with context hooks."""

    def __init__(self, channels: int = 32, kernel_size: int = 3,
                 ctx_s0: nn.Module | None = None, ctx_s1: nn.Module | None = None,
                 ctx_s2: nn.Module | None = None):
        super().__init__()
        self.local_net = LocalFeatureNet(channels)
        self.feat_resnet0 = ResNetV1(channels, kernel_size)
        self.feat_resnet1 = ResNetV1(channels, kernel_size)
        self.pred_net0 = OccGroupPredNet(channels)
        self.pred_net1 = OccGroupPredNet(channels)
        self.prior_net0 = OccGroupPriorNet(channels)
        self.prior_net1 = OccGroupPriorNet(channels)
        self.prior_s0_resnet0 = ResNetV1(channels, kernel_size)
        self.prior_s0_resnet1 = ResNetV1(channels, kernel_size)
        self.prior_s1_resnet0 = ResNetV1(channels, kernel_size)
        self.prior_s1_resnet1 = ResNetV1(channels, kernel_size)
        self.blend_weights = nn.Parameter(torch.full((2, channels), 1.0, dtype=torch.float32))
        # context insertion sites: s0 = before the Q1 prediction, s1 = before the Q2 prediction (direction B:
        # context / probability modelling), s2 = on the features propagated to the children (direction A-like:
        # the feature "transform" of an occupancy codec).
        self.ctx_s0 = ctx_s0
        self.ctx_s1 = ctx_s1
        self.ctx_s2 = ctx_s2
        # node-group split (attached by ELiC when configured; None keeps the state dict of plain ELiC)
        self.split_q1: NodeSplitHead | None = None
        self.split_q2: NodeSplitHead | None = None
        self.split_inject = True

    # The three stages are exposed separately so that the real codec (pcc.coding.codec) can interleave
    # them with arithmetic coding exactly like upstream compress.py / decompress.py.
    def stage1(self, x_C, feats_prop=None, level: LevelInfo | None = None):
        """Features of the level's nodes -> (SparseTensor, logits of Q1 = O & 0xF)."""
        x = SparseTensor(coords=x_C, feats=torch.ones((x_C.shape[0], 1), device=x_C.device))
        feats = self.local_net(x)
        if feats_prop is not None:
            w = torch.softmax(self.blend_weights, dim=0)
            feats = w[0][None, :] * feats + w[1][None, :] * feats_prop
        x.feats = feats
        x = self.feat_resnet0(x)
        x = self.feat_resnet1(x)
        if self.ctx_s0 is not None and level is not None:
            x.feats = self.ctx_s0(x.feats, level)
        logits = self.pred_net0(x.feats)
        if level is not None:   # decoder-known before Q2: read by the "entropy" degree policy at s1 (HB-10)
            level.cache["q1_logits"] = logits.detach()
        return x, logits

    def stage2(self, x, x_O_s0, level: LevelInfo | None = None):
        """Condition on the decoded Q1 -> (SparseTensor, logits of Q2 = O >> 4)."""
        x.feats = x.feats + self.prior_net0(x_O_s0)
        x = self.prior_s0_resnet0(x)
        x = self.prior_s0_resnet1(x)
        if self.ctx_s1 is not None and level is not None:
            x.feats = self.ctx_s1(x.feats, level)
        return x, self.pred_net1(x.feats)

    def stage3(self, x, x_O_s1, level: LevelInfo | None = None):
        """Condition on the decoded Q2 -> features to propagate to the next bit depth."""
        x.feats = x.feats + self.prior_net1(x_O_s1)
        x = self.prior_s1_resnet0(x)
        x = self.prior_s1_resnet1(x)
        if self.ctx_s2 is not None and level is not None:
            return self.ctx_s2(x.feats, level)
        return x.feats

    def split_logits(self, stage: int, x, sym, mask, level, base):
        """Sub-stage B of `stage` (0 = Q1, 1 = Q2): logits of every node, group B's replaced by the split head.

        x: the stage's SparseTensor as returned by stage1 / stage2 (call before the next stage changes it);
        sym: the stage's symbols, only group A's are read (group B's may hold anything, e.g. zeros while decoding).
        """
        head = self.split_q1 if stage == 0 else self.split_q2
        lg = head(x, sym, mask, self.split_inject, level)
        return torch.where(mask[:, None], lg.to(base.dtype), base)

    def forward(self, x_C, x_O_s0, x_O_s1, feats_prop=None, level: LevelInfo | None = None, split=None):
        """split: None, or (mask, level) - group B mask (N,) and the LevelInfo for the split heads' context modules."""
        x, logits_s0 = self.stage1(x_C, feats_prop, level)
        if split is not None:
            logits_s0 = self.split_logits(0, x, x_O_s0, split[0], split[1], logits_s0)
        x, logits_s1 = self.stage2(x, x_O_s0, level)
        if split is not None:
            logits_s1 = self.split_logits(1, x, x_O_s1, split[0], split[1], logits_s1)
        feats = self.stage3(x, x_O_s1, level)
        return node_bits(logits_s0, x_O_s0), node_bits(logits_s1, x_O_s1), feats


CtxBuilder = Callable[[int], "tuple[nn.Module | None, nn.Module | None]"]


# HB-48: order in which the 8 children are split into the two coded groups Q1 (first 4) and Q2 (last 4).
# "nibble" = upstream ELiC (Q1 = O & 0xF, Q2 = O >> 4: one half of the 2x2x2 block, then the other half);
# "parity" = ELiCv2's grouping {1,2,4,7} | {0,3,5,6} (odd / even popcount of the child index = a 3D checkerboard,
# so every Q2 child has its three face neighbours of the block in Q1; independent of the axis order).
OCTANT_ORDERS = {"nibble": (0, 1, 2, 3, 4, 5, 6, 7), "parity": (1, 2, 4, 7, 0, 3, 5, 6)}


def occupancy_luts(grouping: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(256,) forward / inverse lookup tables: coded symbol O' (bit j = child order[j] of O) <-> occupancy O."""
    order = OCTANT_ORDERS[grouping]
    o = torch.arange(256)
    fwd = torch.zeros(256, dtype=torch.long)
    for j, c in enumerate(order):
        fwd |= ((o >> c) & 1) << j
    inv = torch.empty_like(fwd)
    inv[fwd] = o
    return fwd, inv


def split_occupancy(x_O: torch.Tensor, grouping: str = "nibble", lut: torch.Tensor | None = None):
    """Occupancy codes -> (Q1, Q2) coded symbols (4 bits each)."""
    if grouping == "nibble":
        return x_O & 0xF, x_O >> 4
    c = lut[x_O.long()].to(x_O.dtype)
    return c & 0xF, c >> 4


def merge_occupancy(s0: torch.Tensor, s1: torch.Tensor, grouping: str = "nibble", inv: torch.Tensor | None = None):
    """Decoded (Q1, Q2) symbols -> occupancy codes (int32)."""
    c = (s1 * 16 + s0).int()
    return c if grouping == "nibble" else inv[c.long()].int()


class ELiC(nn.Module):
    """ELiC with Bag-of-Encoders (K selectable cores + 1 base core for bit depths <= 6)."""

    def __init__(self, channels: int = 32, kernel_size: int = 3, K: int = 5,
                 ctx_builder: CtxBuilder | None = None, ctx_min_bitdepth: int = 99,
                 octant_grouping: str = "nibble", node_split: dict | None = None,
                 split_ctx_builder: CtxBuilder | None = None):
        super().__init__()
        self.channels, self.kernel_size, self.K = channels, kernel_size, K
        self.ctx_min_bitdepth = ctx_min_bitdepth
        if octant_grouping not in OCTANT_ORDERS:
            raise ValueError(f"octant_grouping {octant_grouping!r}; choose from {sorted(OCTANT_ORDERS)}")
        self.octant_grouping = octant_grouping
        if octant_grouping != "nibble":   # not in the state dict: official checkpoints load unchanged
            fwd, inv = occupancy_luts(octant_grouping)
            self.register_buffer("occ_lut", fwd, persistent=False)
            self.register_buffer("occ_inv", inv, persistent=False)
        self.register_buffer("centers", torch.zeros(K, 32))
        # Build all ELiC cores first so that their initialisation consumes the RNG exactly as plain ELiC does
        # (fair A-vs-B/C comparisons: identical ELiC weights at init), then attach the context modules.
        self.BoE = nn.ModuleList([ELiCCore(channels, kernel_size) for _ in range(K + 1)])
        if ctx_builder is not None:
            for i, core in enumerate(self.BoE):
                # the base core (index K) only codes bit depths <= 6: no context modules unless used there
                if i < K or ctx_min_bitdepth <= 6:
                    core.ctx_s0, core.ctx_s1, core.ctx_s2 = ctx_builder(channels)
        # node-group split heads come last, so every other weight is initialised exactly as without them
        self.node_split = None
        if node_split:
            rule = str(node_split.get("rule", "morton"))
            if rule not in SPLIT_RULES:
                raise ValueError(f"node_split rule {rule!r}; choose from {SPLIT_RULES}")
            self.node_split = dict(rule=rule, min_bitdepth=int(node_split.get("min_bitdepth", 11)),
                                   inject=bool(node_split.get("inject", True)))
            for i, core in enumerate(self.BoE):
                if i < K or self.node_split["min_bitdepth"] <= 6:
                    c1, c2 = split_ctx_builder(channels) if split_ctx_builder is not None else (None, None)
                    core.split_q1 = NodeSplitHead(channels, kernel_size, c1)
                    core.split_q2 = NodeSplitHead(channels, kernel_size, c2)
                    core.split_inject = self.node_split["inject"]
            self.sync_split_heads()

    def sync_split_heads(self) -> None:
        """Split heads <- copies of their stage's own heads (call after loading pretrained ELiC weights)."""
        with torch.no_grad():
            for core in self.BoE:
                if core.split_q1 is not None:
                    core.split_q1.pred.load_state_dict(core.pred_net0.state_dict())
                    core.split_q2.pred.load_state_dict(core.pred_net1.state_dict())

    def split_for_level(self, core: ELiCCore, x_C: torch.Tensor, b: int, total_bitdepth: int, posq,
                        parent_bits, level: LevelInfo | None):
        """(group B mask, LevelInfo for the split heads) at a split level, else None. Shared by forward and codec."""
        if self.node_split is None or b < self.node_split["min_bitdepth"] or core.split_q1 is None:
            return None
        mask = split_groups(x_C[:, 1:], self.node_split["rule"])
        if level is None:
            level = LevelInfo(coords=x_C[:, 1:], bitdepth=b, total_bitdepth=total_bitdepth, posq=posq,
                              parent_bits=parent_bits)
        return mask, level

    # ---------------------------------------------------------------- upstream helpers
    def copy_params_from_first(self, noise_std: float = 0.0) -> None:
        with torch.no_grad():
            src_state = self.BoE[0].state_dict()
            for i in range(1, len(self.BoE)):
                dst_keys = self.BoE[i].state_dict().keys()  # the base core may lack context modules
                self.BoE[i].load_state_dict({k: v for k, v in src_state.items() if k in dst_keys})
                if noise_std > 0.0:
                    for p in self.BoE[i].parameters():
                        p.add_(torch.randn_like(p) * noise_std)

    def select_encoder_index(self, x_O_s0: torch.Tensor, x_O_s1: torch.Tensor) -> int:
        h0 = torch.bincount(x_O_s0.int().view(-1), minlength=16)
        h1 = torch.bincount(x_O_s1.int().view(-1), minlength=16)
        h = torch.cat([h0, h1], dim=0).float()
        h = h / h.sum()
        return int(torch.argmin(torch.norm(self.centers - h[None, :], dim=1)).item())

    @staticmethod
    def compute_bitdepth(coords: torch.Tensor) -> int:
        return math.ceil(math.log2(coords[:, 1:].max().item() + 1))

    @staticmethod
    def build_hierarchy(bxyz: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Morton-order-preserving hierarchy, coarsest (bit depth 2) first: [(coords_b, occ_b), ...]."""
        bxyz, code = mt.morton3_sort(bxyz)
        levels = []
        while True:
            bxyz, code, occ = mt.down_once(bxyz, code)
            levels.append((bxyz.clone(), occ.clone()))
            if ELiC.compute_bitdepth(bxyz) <= 2:
                break
        return levels[::-1]

    # ---------------------------------------------------------------- forward
    def forward(self, bxyz: torch.Tensor, posq: float | None = None, return_details: bool = False,
                sensor: dict | None = None) -> dict:
        """Estimated code length of one frame.

        Args:
            bxyz: (N, 4) int32 [batch=0, x, y, z] quantised coordinates (duplicates allowed, as upstream).
            posq: quantisation step (mm) of these coordinates; needed by context modules that use the
                  sensor origin (angles / range). Upstream training uses posQ=4.
            return_details: also return per-level / per-node bits.
            sensor: the scan's sensor model (side information) for context modules that use the acquisition
                    graph (cone_prior): dict(m, a, c, rot, valid); stored in every LevelInfo.cache["sensor"].
        """
        n_in = bxyz.shape[0]
        levels = self.build_hierarchy(bxyz)
        total_bitdepth = 2 + len(levels)
        total_bits = bxyz.new_zeros((), dtype=torch.float32)
        feats_prop, parent_bits = None, None
        details = []
        for i, (x_C, x_O) in enumerate(levels):
            b = 2 + i
            if self.octant_grouping == "nibble":
                x_O_s0 = x_O & 0xF
                x_O_s1 = x_O >> 4
            else:
                x_O_s0, x_O_s1 = split_occupancy(x_O, self.octant_grouping, self.occ_lut)
            enc_idx = self.K if b <= 6 else self.select_encoder_index(x_O_s0, x_O_s1)
            level = None
            if b >= self.ctx_min_bitdepth:
                level = LevelInfo(coords=x_C[:, 1:], bitdepth=b, total_bitdepth=total_bitdepth,
                                  posq=posq, parent_bits=parent_bits)
                if sensor is not None:
                    level.cache["sensor"] = sensor
            split = self.split_for_level(self.BoE[enc_idx], x_C, b, total_bitdepth, posq, parent_bits, level)
            bits_s0, bits_s1, feats = self.BoE[enc_idx](x_C, x_O_s0, x_O_s1, feats_prop, level, split)
            total_bits = total_bits + bits_s0.sum() + bits_s1.sum()
            nb = (bits_s0 + bits_s1).detach()
            if return_details:
                details.append(dict(bitdepth=b, enc_idx=enc_idx, coords=x_C[:, 1:], occ=x_O,
                                    bits_s0=bits_s0.detach(), bits_s1=bits_s1.detach(), parent_bits=parent_bits,
                                    group_b=None if split is None else split[0]))
            feats_prop = mt.upscale_feature(x_O, feats)
            parent_bits = mt.upscale_feature(x_O, nb[:, None]).squeeze(1)
        out = dict(bits=total_bits, n_points=n_in, bpp=total_bits / n_in, total_bitdepth=total_bitdepth)
        if return_details:
            out["levels"] = details
        return out


def load_official_checkpoint(model: ELiC, path: str, map_location="cpu") -> None:
    """Load an upstream ELiCv1 state dict (drops the unused FOG/FCG helper weights)."""
    sd = torch.load(path, map_location=map_location)
    sd = {k: v for k, v in sd.items() if not k.startswith(("fog.", "fcg."))}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if ".ctx_s" not in k and ".split_q" not in k]  # context / split modules are new
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    model.sync_split_heads()
