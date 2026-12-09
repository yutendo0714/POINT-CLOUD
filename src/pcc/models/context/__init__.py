"""Context modules inserted into ELiC cores (see pcc.models.elic.model.ELiCCore).

Insertion sites: s0 = before the Q1 prediction, s1 = before the Q2 prediction (direction B: context /
probability modelling), s2 = on the features propagated to the children (direction A-like: the feature
transform of an occupancy codec).

ctx config (model.ctx in configs/experiments/*.yaml), two forms:

  # legacy: one module type, same settings at every listed site
  ctx: {name: gfa3d, where: [s0, s1], min_bitdepth: 11, select: cos, ...}

  # per-site: a module config, or a list of module configs applied in order (stack), per site
  ctx:
    min_bitdepth: 11
    sites:
      s0: [{name: spe}, {name: gfa3d, select: cos}]
      s1: {name: gfa3d, global_k: 256, use_local: false}
      s2: {name: gfa3d}

  # window GFA (ADR-0009): two layers per site, Morton windows then scan windows
  ctx:
    min_bitdepth: 11
    sites:
      s0: [{name: gfa_window, order: morton}, {name: gfa_window, order: scan}]
      s1: [{name: gfa_window, order: morton}, {name: gfa_window, order: scan}]
"""
from __future__ import annotations

import torch.nn as nn

from .cone import ConePrior
from .gfa3d import GFA3D
from .gfa_window import GFAWindow
from .gpool import GlobalPool
from .prev import PrevPrior
from .ray import RayPrior
from .spe import SphericalPE

_RESERVED = ("name", "where", "min_bitdepth", "sites")
_MODULES = {"gfa3d": GFA3D, "gfa_window": GFAWindow, "spe": SphericalPE, "gpool": GlobalPool,
            "cone_prior": ConePrior, "ray_prior": RayPrior, "prev_prior": PrevPrior}
SITES = ("s0", "s1", "s2")


class CtxStack(nn.Module):
    """Several context modules applied in sequence at one insertion site."""

    def __init__(self, mods):
        super().__init__()
        self.mods = nn.ModuleList(mods)

    def forward(self, x, level):
        for m in self.mods:
            x = m(x, level)
        return x


def _build_one(cfg: dict, channels: int) -> nn.Module:
    cfg = dict(cfg)
    name = cfg.pop("name", "gfa3d")
    if name not in _MODULES:
        raise ValueError(f"unknown context module {name!r}; choose from {sorted(_MODULES)}")
    return _MODULES[name](channels, **cfg)


def _build_site(spec, channels: int):
    if spec is None:
        return None
    if isinstance(spec, (list, tuple)):
        mods = [_build_one(s, channels) for s in spec]
        return mods[0] if len(mods) == 1 else CtxStack(mods)
    return _build_one(spec, channels)


def make_ctx_builder(ctx_cfg: dict):
    """Return builder(channels) -> (module | None for s0, s1, s2)."""
    if "sites" in ctx_cfg:
        sites = ctx_cfg["sites"]
        unknown = set(sites) - set(SITES)
        if unknown:
            raise ValueError(f"unknown sites {unknown}; use {SITES}")

        def builder(channels: int):
            return tuple(_build_site(sites.get(s), channels) for s in SITES)

        return builder

    name = ctx_cfg.get("name", "gfa3d")
    where = ctx_cfg.get("where", ["s0", "s1"])
    kwargs = {k: v for k, v in ctx_cfg.items() if k not in _RESERVED}

    def builder(channels: int):
        return tuple(_build_one(dict(kwargs, name=name), channels) if s in where else None for s in SITES)

    return builder


__all__ = ["ConePrior", "RayPrior", "GFA3D", "GFAWindow", "SphericalPE", "GlobalPool", "CtxStack", "make_ctx_builder", "SITES"]
