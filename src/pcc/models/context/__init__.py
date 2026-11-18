"""Context modules inserted into ELiC cores (see pcc.models.elic.model.ELiCCore).

ctx config (model.ctx in configs/experiments/*.yaml):
  name: gfa3d | spe      which module (GFA-3D graph aggregation, or spherical PE control)
  where: [s0, s1]        before the stage-1 and/or stage-2 prediction
  min_bitdepth: 11       enable for bit-depth levels >= this
  ...                    remaining keys are passed to the module constructor
"""
from __future__ import annotations

from .gfa3d import GFA3D
from .spe import SphericalPE

_RESERVED = ("name", "where", "min_bitdepth")
_MODULES = {"gfa3d": GFA3D, "spe": SphericalPE}


def make_ctx_builder(ctx_cfg: dict):
    """Return builder(channels) -> (module for stage-1 context | None, module for stage-2 context | None)."""
    name = ctx_cfg.get("name", "gfa3d")
    if name not in _MODULES:
        raise ValueError(f"unknown context module {name!r}; choose from {sorted(_MODULES)}")
    cls = _MODULES[name]
    where = ctx_cfg.get("where", ["s0", "s1"])
    kwargs = {k: v for k, v in ctx_cfg.items() if k not in _RESERVED}

    def builder(channels: int):
        return (cls(channels, **kwargs) if "s0" in where else None,
                cls(channels, **kwargs) if "s1" in where else None)

    return builder


__all__ = ["GFA3D", "SphericalPE", "make_ctx_builder"]
