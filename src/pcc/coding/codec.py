"""Real entropy coding for the ELiC port, including context modules (GFA-3D / spherical PE).

Bitstream layout (as upstream compress.py, plus explicit level count):
  posQ (int16) | n_base (int8) | base coords (n_base x 3, int8, bit depth 2) | n_levels (uint8)
  | encoder index per level (uint8 x n_levels) | arithmetic-coded payload
Per level: Q1 = O & 0xF then Q2 = O >> 4 are coded with 16-symbol CDFs (upstream 16-bit AC, csrc/).
With a node-group split (model.node_split, ADR-0011) a split level codes Q1(A), Q1(B), Q2(A), Q2(B) as four chunks;
group B's CDFs are computed after group A's symbols of the stage are decoded.

The decoder rebuilds every level's coordinates (Morton-order-preserving upscaling), features, sensor
origin (posQ, number of levels) and parent coding costs exactly as the encoder did, so context modules
see identical inputs on both sides. `roundtrip()` checks that the decoded point set equals the input.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pcc.models.elic import ELiC, LevelInfo
from pcc.models.elic import morton as mt
from pcc.models.elic.model import merge_occupancy, node_bits, split_occupancy

UP = Path(__file__).resolve().parents[3] / "third_party" / "ELiCv1"
_AC = None


def ac_ext():
    """Upstream 16-bit arithmetic coder (C++, JIT-compiled once into $TORCH_EXTENSIONS_DIR)."""
    global _AC
    if _AC is None:
        from torch.utils.cpp_extension import load

        _AC = load(name="elic_ac_ext", sources=[str(UP / "csrc" / "arithmetic_coding.cpp")],
                   extra_cflags=["-O3"], with_cuda=False, verbose=False)
    return _AC


@torch.no_grad()
def cdf16(logits: torch.Tensor) -> torch.Tensor:
    """(N, 17) int16 CDF exactly as upstream (softmax, cumsum, op._convert_to_int_and_normalize)."""
    probs = F.softmax(logits.float(), dim=-1)
    cdf = torch.cat((probs[:, 0:1] * 0, probs.cumsum(dim=-1)), dim=-1)
    Lp = cdf.shape[-1]
    cdf = (cdf * (2.0 ** 16 - (Lp - 1))).round().to(torch.int16)
    cdf.add_(torch.arange(Lp, dtype=torch.int16, device=cdf.device))
    return cdf.cpu()


def _level_info(model: ELiC, coords, b, B, posq, parent_bits):
    if b < model.ctx_min_bitdepth:
        return None
    return LevelInfo(coords=coords, bitdepth=b, total_bitdepth=B, posq=float(posq), parent_bits=parent_bits)


def _encode_stage(enc, core, stage: int, x, lg, sym, split):
    """Code one stage's symbols (one chunk, or group A then group B). Returns the logits used for every node."""
    if split is None:
        enc.encode_chunk(cdf16(lg), sym.to(torch.int16).cpu())
        return lg
    mask, lvl = split
    a = ~mask
    if a.any():
        enc.encode_chunk(cdf16(lg[a]), sym[a].to(torch.int16).cpu())
    lg = core.split_logits(stage, x, sym, mask, lvl, lg)   # reads group A's symbols only
    if mask.any():
        enc.encode_chunk(cdf16(lg[mask]), sym[mask].to(torch.int16).cpu())
    return lg


def _decode_stage(dec, core, stage: int, x, lg, split, device):
    """Inverse of _encode_stage -> (symbols (N,) long, logits)."""
    if split is None:
        return dec.decode_chunk(cdf16(lg)).to(device).long(), lg
    mask, lvl = split
    a = ~mask
    sym = torch.zeros(lg.shape[0], dtype=torch.long, device=device)
    if a.any():
        sym[a] = dec.decode_chunk(cdf16(lg[a])).to(device).long()
    lg = core.split_logits(stage, x, sym, mask, lvl, lg)   # group B's entries of sym are still placeholders
    if mask.any():
        sym[mask] = dec.decode_chunk(cdf16(lg[mask])).to(device).long()
    return sym, lg


@torch.no_grad()
def encode(model: ELiC, bxyz: torch.Tensor, posq: int) -> bytes:
    levels = model.build_hierarchy(bxyz)
    B = 2 + len(levels)
    enc = ac_ext().ArithmeticEncoder16()
    feats_prop, parent_bits, enc_idx = None, None, []
    for i, (x_C, x_O) in enumerate(levels):
        b = 2 + i
        if getattr(model, "octant_grouping", "nibble") == "nibble":
            s0, s1 = x_O & 0xF, x_O >> 4
        else:   # HB-48: parity grouping of the children
            s0, s1 = split_occupancy(x_O, model.octant_grouping, model.occ_lut)
        k = model.K if b <= 6 else model.select_encoder_index(s0, s1)
        core = model.BoE[k]
        level = _level_info(model, x_C[:, 1:], b, B, posq, parent_bits)
        split = model.split_for_level(core, x_C, b, B, float(posq), parent_bits, level) \
            if hasattr(model, "split_for_level") else None
        x, lg0 = core.stage1(x_C, feats_prop, level)
        lg0 = _encode_stage(enc, core, 0, x, lg0, s0, split)
        x, lg1 = core.stage2(x, s0, level)
        lg1 = _encode_stage(enc, core, 1, x, lg1, s1, split)
        enc_idx.append(k)
        if i < len(levels) - 1:
            feats_prop = mt.upscale_feature(x_O, core.stage3(x, s1, level))
            nb = node_bits(lg0, s0) + node_bits(lg1, s1)
            parent_bits = mt.upscale_feature(x_O, nb[:, None]).squeeze(1)
    payload = enc.finish()
    base = levels[0][0][:, 1:].cpu().numpy().astype(np.int8)
    head = struct.pack("<hb", int(posq), base.shape[0]) + base.tobytes()
    head += struct.pack("<B", len(enc_idx)) + bytes(enc_idx)
    return head + payload


@torch.no_grad()
def decode(model: ELiC, data: bytes, device: str = "cuda") -> tuple[torch.Tensor, int]:
    """Returns (N, 3) int32 decoded coordinates (Morton order) and posQ."""
    posq, n_base = struct.unpack_from("<hb", data, 0)
    off = 3
    base = np.frombuffer(data, dtype=np.int8, count=n_base * 3, offset=off).reshape(-1, 3).astype(np.int32)
    off += n_base * 3
    (n_lv,) = struct.unpack_from("<B", data, off)
    off += 1
    enc_idx = list(data[off:off + n_lv])
    off += n_lv
    dec = ac_ext().ArithmeticDecoder16()
    dec.reset(data[off:])
    B = 2 + n_lv
    c = torch.from_numpy(base).to(device)
    x_C = torch.cat([torch.zeros_like(c[:, :1]), c], dim=1)
    feats_prop, parent_bits = None, None
    for i, k in enumerate(enc_idx):
        b = 2 + i
        core = model.BoE[k]
        level = _level_info(model, x_C[:, 1:], b, B, posq, parent_bits)
        split = model.split_for_level(core, x_C, b, B, float(posq), parent_bits, level) \
            if hasattr(model, "split_for_level") else None
        x, lg0 = core.stage1(x_C, feats_prop, level)
        s0, lg0 = _decode_stage(dec, core, 0, x, lg0, split, device)
        x, lg1 = core.stage2(x, s0, level)
        s1, lg1 = _decode_stage(dec, core, 1, x, lg1, split, device)
        x_O = (s1 * 16 + s0).int()
        if getattr(model, "octant_grouping", "nibble") != "nibble":
            x_O = merge_occupancy(s0, s1, model.octant_grouping, model.occ_inv)
        if i < n_lv - 1:
            feats = core.stage3(x, s1, level)
            nb = node_bits(lg0, s0) + node_bits(lg1, s1)
            parent_bits = mt.upscale_feature(x_O, nb[:, None]).squeeze(1)
            x_C, feats_prop = mt.upscale_coordinate_feature(x_C, x_O, feats)
        else:
            x_C = mt.upscale_coordinate(x_C, x_O)
    return x_C[:, 1:].int(), posq


@torch.no_grad()
def roundtrip(model: ELiC, bxyz: torch.Tensor, posq: int) -> dict:
    """Encode + decode one frame; check exact reconstruction of the quantised point set."""
    model.eval()
    data = encode(model, bxyz, posq)
    rec, _ = decode(model, data, device=str(bxyz.device))
    ref = torch.unique(bxyz[:, 1:].int(), dim=0)
    rec_u = torch.unique(rec, dim=0)
    exact = ref.shape == rec_u.shape and bool(torch.equal(ref, rec_u))
    est = float(model(bxyz, posq=posq)["bits"])
    return dict(bytes=len(data), bpp=len(data) * 8 / bxyz.shape[0], est_bpp=est / bxyz.shape[0], exact=exact)
