"""Model construction from config dicts (configs/experiments/*.yaml -> `model:` section)."""
from __future__ import annotations

from pcc.models.elic import ELiC


def build_model(mcfg: dict):
    """model.name: elic (default) | reno | offset (post-decoding offset network, task: offset)
    | transform (PCGCv2-type learned transform coding, task: transform)."""
    if mcfg.get("name") == "offset":
        return _build_offset(mcfg)
    if mcfg.get("name") == "transform":
        return _build_transform(mcfg)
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
                K=int(mcfg.get("K", 5)), ctx_builder=builder, ctx_min_bitdepth=min_b,
                octant_grouping=str(mcfg.get("octant_grouping", "nibble")))


def _build_offset(mcfg: dict):
    """SparsePCGC's offset network (TorchSparse port) with optional context modules at ctx_where."""
    from pcc.models.offset import OffsetNet

    ctx = mcfg.get("ctx")
    builder = None
    if ctx:
        from pcc.models.context import _build_one

        one = {k: v for k, v in ctx.items() if k not in ("where", "min_bitdepth", "sites")}
        builder = lambda c: _build_one(dict(one), c)  # noqa: E731  (one module per site)
    return OffsetNet(channels=int(mcfg.get("channels", 128)), kernel_size=int(mcfg.get("kernel_size", 5)),
                     block_layers=int(mcfg.get("block_layers", 3)), ctx_builder=builder,
                     ctx_where=tuple(mcfg.get("ctx_where", ["first"]) if ctx else ()))


def _build_transform(mcfg: dict):
    """PCGCv2 (TorchSparse port) with optional GLIC-faithful context modules in the transforms (ctx_where:
    enc0 / enc1 / enc2 / dec0 / dec1 / dec2; one module per site, all of the type given by ctx)."""
    from pcc.models.transform import PCGCv2

    ctx = mcfg.get("ctx")
    builder = None
    if ctx:
        from pcc.models.context import _build_one

        one = {k: v for k, v in ctx.items() if k not in ("where", "min_bitdepth", "sites")}
        builder = lambda c: _build_one(dict(one), c)  # noqa: E731
    return PCGCv2(enc_channels=tuple(mcfg.get("enc_channels", (1, 16, 32, 64, 32, 8))),
                  dec_channels=tuple(mcfg.get("dec_channels", (8, 64, 32, 16))), ctx_builder=builder,
                  ctx_where=tuple(mcfg.get("ctx_where", []) if ctx else ()),
                  latent_prior=str(mcfg.get("latent_prior", "factorized")), prior_width=int(mcfg.get("prior_width", 32)))
