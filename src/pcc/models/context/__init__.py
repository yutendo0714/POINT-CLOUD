"""Context modules inserted into ELiC cores (see pcc.models.elic.model.ELiCCore)."""
from __future__ import annotations

from .gfa3d import GFA3D

_RESERVED = ("name", "where", "min_bitdepth")


def make_ctx_builder(ctx_cfg: dict):
    """Return builder(channels) -> (module for stage-1 context | None, module for stage-2 context | None)."""
    name = ctx_cfg.get("name", "gfa3d")
    where = ctx_cfg.get("where", ["s0", "s1"])
    kwargs = {k: v for k, v in ctx_cfg.items() if k not in _RESERVED}
    if name != "gfa3d":
        raise ValueError(f"unknown context module {name!r}")

    def builder(channels: int):
        return (GFA3D(channels, **kwargs) if "s0" in where else None,
                GFA3D(channels, **kwargs) if "s1" in where else None)

    return builder


__all__ = ["GFA3D", "make_ctx_builder"]
