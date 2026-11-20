"""Model construction from config dicts (configs/experiments/*.yaml -> `model:` section)."""
from __future__ import annotations

from pcc.models.elic import ELiC


def build_model(mcfg: dict):
    """model.name: elic (default) | reno."""
    ctx = mcfg.get("ctx")
    builder, min_b = None, 99
    if ctx:
        from pcc.models.context import make_ctx_builder  # graph context modules (GFA-3D etc.)

        builder = make_ctx_builder(ctx)
        min_b = int(ctx.get("min_bitdepth", 11))
    name = mcfg.get("name", "elic")
    if name == "reno":
        from pcc.models.reno import RENO

        return RENO(channels=int(mcfg.get("channels", 32)), kernel_size=int(mcfg.get("kernel_size", 3)),
                    ctx_builder=builder, ctx_min_bitdepth=min_b)
    if name != "elic":
        raise ValueError(f"unknown model {name!r}")
    return ELiC(channels=int(mcfg.get("channels", 32)), kernel_size=int(mcfg.get("kernel_size", 3)),
                K=int(mcfg.get("K", 5)), ctx_builder=builder, ctx_min_bitdepth=min_b)
