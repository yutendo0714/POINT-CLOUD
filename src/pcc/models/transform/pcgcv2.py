"""PCGCv2 (Wang et al., DCC 2021; github NJUVISION/PCGCv2, MIT) in TorchSparse: learned transform coding of point
cloud geometry - the GLIC-faithful setting (graph aggregation inside the analysis / synthesis transforms, HB-26).

Upstream (MinkowskiEngine):
  Encoder(channels=[1,16,32,64,32,8]): conv0 3^3 -> down0 (2^3, stride 2) -> 3 x IRN(32) -> conv1 -> down1
      -> 3 x IRN(64) -> conv2 -> down2 -> 3 x IRN(32) -> conv3 (32 -> 8): latent y at 1/8 resolution
  EntropyBottleneck(8): factorised prior (Balle et al. 2018); uniform noise in training, rounding at test time
  Decoder(channels=[8,64,32,16]): 3 x [generative transpose (2^3, stride 2: 8 children per voxel) -> conv
      -> 3 x IRN -> conv_cls (occupancy logit) -> keep the top-k (k = number of points of that scale, side
      information); in training the ground-truth voxels are kept as well]
  Loss (trainer.py): alpha * sum_s BCE_s (bits, mean over the candidates of stage s) + beta * latent bits / #points
The voxels of the 1/8 scale are coded losslessly (upstream: G-PCC; here: ELiC, counted separately).

Port:
  * 3^3 and 1^3 convolutions are TorchSparse layers (same kernel layout as ME: checked for the offset network).
  * The stride-2 down-convolution and the generative transpose are written out. Child 2p + o of parent p uses
    kernel index o_x + 2 o_y + 4 o_z in both directions (measured on ME 0.5.4). With x as the lowest Morton bit
    this is also the children's Morton order.
  * Every scale is kept in its own voxel units (stride 1) and in Morton order, so context modules get a
    LevelInfo exactly as in ELiC (scale s of a frame at bit depth B has bit depth B - s).
  * Parameter names mirror upstream; load_official_pcgcv2() maps an official checkpoint by name.
GLIC-faithful context hooks (ctx_where): enc0 / enc1 / enc2 after the encoder's IRN blocks (scales 1 / 2 / 3),
dec0 / dec1 / dec2 after the decoder's IRN blocks, before the occupancy classifier (scales 2 / 1 / 0). The modules
are zero-initialised residuals: an untrained context leaves the network unchanged.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchsparse.nn as spnn
from torchsparse import SparseTensor

from pcc.models.elic.model import LevelInfo
from pcc.models.elic.morton import morton3_code

OCTANTS = [(k & 1, (k >> 1) & 1, (k >> 2) & 1) for k in range(8)]   # kernel index -> (o_x, o_y, o_z)
ENC_SITES = {"enc0": 1, "enc1": 2, "enc2": 3}                       # site -> scale
DEC_SITES = {"dec0": 2, "dec1": 1, "dec2": 0}


def sparse(coords: torch.Tensor, feats: torch.Tensor) -> SparseTensor:
    """(N, 3) voxel coordinates of one frame (batch 0) + features -> TorchSparse tensor."""
    bxyz = torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1).int()
    return SparseTensor(coords=bxyz, feats=feats)


def _like(x: SparseTensor, feats: torch.Tensor) -> SparseTensor:
    y = SparseTensor(coords=x.coords, feats=feats, stride=x.stride, spatial_range=x.spatial_range)
    y._caches = x._caches
    return y


def isin(coords: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """(N,) bool: which rows of coords (N, 3) are voxels of ref (M, 3)."""
    return torch.isin(morton3_code(coords.long()), morton3_code(ref.long()))


class IRN(nn.Module):
    """PCGCv2's InceptionResNet (branches C/4 -> C/2 and C/4 -> C/4 -> C/2, concatenated, residual)."""

    def __init__(self, channels: int):
        super().__init__()
        c2, c4 = channels // 2, channels // 4
        self.conv0_0 = spnn.Conv3d(channels, c4, 3, bias=True)
        self.conv0_1 = spnn.Conv3d(c4, c2, 3, bias=True)
        self.conv1_0 = spnn.Conv3d(channels, c4, 1, bias=True)
        self.conv1_1 = spnn.Conv3d(c4, c4, 3, bias=True)
        self.conv1_2 = spnn.Conv3d(c4, c2, 1, bias=True)
        self.relu = spnn.ReLU(True)

    def forward(self, x: SparseTensor) -> SparseTensor:
        out0 = self.conv0_1(self.relu(self.conv0_0(x)))
        out1 = self.conv1_2(self.relu(self.conv1_1(self.relu(self.conv1_0(x)))))
        return _like(x, torch.cat([out0.feats, out1.feats], dim=1) + x.feats)


def irn_blocks(channels: int, n: int = 3) -> nn.Sequential:
    return nn.Sequential(*[IRN(channels) for _ in range(n)])


class _Kernel2(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.kernel = nn.Parameter(torch.empty(8, cin, cout))
        self.bias = nn.Parameter(torch.empty(1, cout))
        bound = 1.0 / math.sqrt(cin * 8)
        nn.init.uniform_(self.kernel, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)


class Down2(_Kernel2):
    """ME MinkowskiConvolution(kernel_size=2, stride=2): parent p sums kernel[o] applied to its children 2p + o."""

    def forward(self, coords: torch.Tensor, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parent = coords >> 1
        k = (coords[:, 0] & 1) + 2 * (coords[:, 1] & 1) + 4 * (coords[:, 2] & 1)
        code, inv = torch.unique(morton3_code(parent.long()), return_inverse=True)   # parents in Morton order
        pc = torch.empty((code.shape[0], 3), dtype=coords.dtype, device=coords.device)
        pc[inv] = parent
        out = feats.new_zeros((code.shape[0], self.kernel.shape[2]))
        for o in range(8):
            m = k == o
            if bool(m.any()):   # under autocast the product is half precision whatever the inputs: cast back
                out.index_add_(0, inv[m], (feats[m] @ self.kernel[o].to(feats.dtype)).to(out.dtype))
        return pc, out + self.bias.to(out.dtype)


class GenUp2(_Kernel2):
    """ME MinkowskiGenerativeConvolutionTranspose(kernel_size=2, stride=2): child 2p + o gets f_p @ kernel[o]."""

    def forward(self, coords: torch.Tensor, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        oct_ = torch.tensor(OCTANTS, dtype=coords.dtype, device=coords.device)
        child = (coords.unsqueeze(1) * 2 + oct_.unsqueeze(0)).reshape(-1, 3)          # parent-major
        f = torch.einsum("pc,kcd->pkd", feats, self.kernel.to(feats.dtype)).reshape(child.shape[0], -1)
        f = f + self.bias.to(f.dtype)
        perm = torch.argsort(morton3_code(child.long()))
        return child[perm], f[perm]


class Encoder(nn.Module):
    def __init__(self, channels=(1, 16, 32, 64, 32, 8)):
        super().__init__()
        c = channels
        self.conv0 = spnn.Conv3d(c[0], c[1], 3, bias=True)
        self.down0 = Down2(c[1], c[2])
        self.block0 = irn_blocks(c[2])
        self.conv1 = spnn.Conv3d(c[2], c[2], 3, bias=True)
        self.down1 = Down2(c[2], c[3])
        self.block1 = irn_blocks(c[3])
        self.conv2 = spnn.Conv3d(c[3], c[3], 3, bias=True)
        self.down2 = Down2(c[3], c[4])
        self.block2 = irn_blocks(c[4])
        self.conv3 = spnn.Conv3d(c[4], c[5], 3, bias=True)


class Decoder(nn.Module):
    def __init__(self, channels=(8, 64, 32, 16)):
        super().__init__()
        c = channels
        for i in range(3):
            setattr(self, f"up{i}", GenUp2(c[i], c[i + 1]))
            setattr(self, f"conv{i}", spnn.Conv3d(c[i + 1], c[i + 1], 3, bias=True))
            setattr(self, f"block{i}", irn_blocks(c[i + 1]))
            setattr(self, f"conv{i}_cls", spnn.Conv3d(c[i + 1], 1, 3, bias=True))


class EntropyBottleneck(nn.Module):
    """Factorised prior (upstream entropy_model.py; parameter names kept). One deliberate difference: the sign trick never
    yields 0 at an exact tie of the lower / upper logits (upstream then returns likelihood 0, i.e. ~30 bits, for a bin that
    holds the whole mass)."""

    def __init__(self, channels: int, init_scale: float = 8.0, filters=(3, 3, 3)):
        super().__init__()
        filters = (1,) + tuple(filters) + (1,)
        scale = float(init_scale) ** (1 / (len(filters) - 1))
        self._matrices, self._biases, self._factors = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        for i in range(len(filters) - 1):
            init = math.log(math.expm1(1.0 / scale / filters[i + 1]))
            self._matrices.append(nn.Parameter(torch.full((channels, filters[i + 1], filters[i]), init)))
            self._biases.append(nn.Parameter(torch.empty(channels, filters[i + 1], 1).uniform_(-0.5, 0.5)))
            self._factors.append(nn.Parameter(torch.zeros(channels, filters[i + 1], 1)))

    def _logits_cumulative(self, x: torch.Tensor) -> torch.Tensor:
        for m, b, f in zip(self._matrices, self._biases, self._factors):
            x = torch.matmul(F.softplus(m), x) + b
            x = x + torch.tanh(f) * torch.tanh(x)
        return x

    def likelihood(self, y: torch.Tensor) -> torch.Tensor:
        """(N, C) values -> (N, C) probability mass of the unit bin around each value (float32)."""
        v = y.float().t().unsqueeze(1)                                     # (C, 1, N)
        lower = self._logits_cumulative(v - 0.5)
        upper = self._logits_cumulative(v + 0.5)
        # upstream: sign = -sign(lower + upper). At an exact tie (sum == 0, seen on the CPU for near-delta channels whose
        # bin is centred on the mass) upstream's sign is 0 and the likelihood becomes 0 instead of ~1; never let it be 0
        sign = torch.where(lower + upper > 0, -1.0, 1.0).to(lower.dtype).detach()
        lik = torch.abs(torch.sigmoid(sign * upper) - torch.sigmoid(sign * lower))
        return lik.squeeze(1).t()

    def forward(self, y: torch.Tensor, mode: str | None = "noise") -> tuple[torch.Tensor, torch.Tensor]:
        y = y.float()
        if mode == "noise":
            y = y + torch.empty_like(y).uniform_(-0.5, 0.5)
        elif mode == "round":
            y = y + (torch.round(y) - y).detach()                           # straight-through rounding
        return y, torch.clamp(self.likelihood(y), min=1e-9)


def gaussian_bin_likelihood(y_hat: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Mass of the unit bin around y_hat under N(mu, sigma) (float32; computed on the left tail for stability, as
    CompressAI's GaussianConditional). With uniform noise in training this is the density of y + u."""
    v = (y_hat.float() - mu.float()).abs()
    s = sigma.float()
    lik = torch.special.ndtr((0.5 - v) / s) - torch.special.ndtr((-0.5 - v) / s)
    return torch.clamp(lik, min=1e-9)


def _quantise(y: torch.Tensor, mu: torch.Tensor, mode: str | None) -> torch.Tensor:
    if mode == "noise":
        return y + torch.empty_like(y).uniform_(-0.5, 0.5)
    if mode == "round":                                                    # integer offsets from the mean; straight-through
        r = y - mu
        return mu + r + (torch.round(r) - r).detach()
    return y


class SkeletonPrior(nn.Module):
    """HB-67: conditional prior of the latent y (at the 1/8-scale voxels c3) given the skeleton c3 itself, which the
    decoder already has (coded by ELiC) - a hyperprior that costs no bits. A small sparse CNN on the skeleton's occupancy
    predicts a mean and a scale per latent channel; Gaussian conditional likelihood (Balle et al. 2018, Minnen et al.
    2018). checkerboard (He et al. 2021): voxels with even x + y + z (anchors) are coded first from the skeleton alone;
    the others also see the decoded anchor latents of their 3^3 neighbourhood (inputs at non-anchors are zeroed, so no
    latent of a non-anchor ever reaches a prediction)."""

    def __init__(self, channels: int, width: int = 32, checkerboard: bool = False, scale_bound: float = 0.11,
                 init_scale: float = 10.0):
        super().__init__()
        self.channels, self.checkerboard, self.scale_bound = channels, checkerboard, scale_bound
        self.net = nn.Sequential(spnn.Conv3d(1, width, 3, bias=True), spnn.ReLU(True),
                                 spnn.Conv3d(width, width, 3, bias=True), spnn.ReLU(True),
                                 spnn.Conv3d(width, width, 3, bias=True), spnn.ReLU(True))
        self.head = spnn.Conv3d(width, 2 * channels, 1, bias=True)
        if checkerboard:
            self.ctx = nn.Sequential(spnn.Conv3d(channels + 1, width, 3, bias=True), spnn.ReLU(True),
                                     spnn.Conv3d(width, width, 3, bias=True), spnn.ReLU(True))
            self.head2 = spnn.Conv3d(2 * width, 2 * channels, 1, bias=True)
        # start with a wide prior (scale ~init_scale), like the factorised prior (init_scale 8): a narrow initial
        # Gaussian (~0.8) made the rate pull the latent onto the mean before the decoder used it - the smoke run's latent
        # went 8.4 -> 1.4 bpp in 200 steps with the BCE stuck (2026-12-01), the alpha = 1 collapse again
        logit = math.log(math.expm1(init_scale - scale_bound))
        with torch.no_grad():
            for head in [self.head] + ([self.head2] if checkerboard else []):
                head.bias[channels:].fill_(logit)

    def _params(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, s = raw.float().split(self.channels, dim=1)
        return mu, self.scale_bound + F.softplus(s)

    def forward(self, y: torch.Tensor, c3: torch.Tensor, mode: str | None = "noise") -> tuple[torch.Tensor, torch.Tensor]:
        """y (N, C) at the voxels c3 (N, 3) -> (y_hat, likelihood), both (N, C) float32."""
        y = y.float()
        x = sparse(c3, torch.ones((c3.shape[0], 1), device=y.device))
        h = self.net(x)
        mu, sigma = self._params(self.head(h).feats)
        if not self.checkerboard:
            y_hat = _quantise(y, mu, mode)
            return y_hat, gaussian_bin_likelihood(y_hat, mu, sigma)
        anchor = ((c3[:, 0] + c3[:, 1] + c3[:, 2]) & 1) == 0
        a = anchor.unsqueeze(1)
        y_hat_a = _quantise(y, mu, mode)                                    # used at the anchors only
        ctx_in = torch.cat([y_hat_a * a, a.to(y_hat_a.dtype)], dim=1)
        c = self.ctx(_like(h, ctx_in.to(h.feats.dtype)))
        mu2, sigma2 = self._params(self.head2(_like(h, torch.cat([h.feats, c.feats], dim=1))).feats)
        mu = torch.where(a, mu, mu2)
        sigma = torch.where(a, sigma, sigma2)
        y_hat = torch.where(a, y_hat_a, _quantise(y, mu2, mode))
        return y_hat, gaussian_bin_likelihood(y_hat, mu, sigma)


class PCGCv2(nn.Module):
    """PCGCv2 with optional GLIC-faithful context modules in the transforms."""

    def __init__(self, enc_channels=(1, 16, 32, 64, 32, 8), dec_channels=(8, 64, 32, 16), ctx_builder=None,
                 ctx_where: tuple | list = (), latent_prior: str = "factorized", prior_width: int = 32):
        super().__init__()
        self.encoder = Encoder(enc_channels)
        self.decoder = Decoder(dec_channels)
        # latent prior: "factorized" (upstream), "skeleton" or "skeleton_cb" (HB-67: conditioned on the 1/8-scale
        # voxels, without / with the checkerboard pass)
        if latent_prior not in ("factorized", "skeleton", "skeleton_cb"):
            raise ValueError(f"unknown latent_prior {latent_prior!r}")
        self.latent_prior = latent_prior
        if latent_prior == "factorized":
            self.entropy_bottleneck = EntropyBottleneck(enc_channels[-1])
        else:
            self.skeleton_prior = SkeletonPrior(enc_channels[-1], prior_width, checkerboard=latent_prior == "skeleton_cb")
        unknown = set(ctx_where) - set(ENC_SITES) - set(DEC_SITES)
        if unknown:
            raise ValueError(f"unknown transform context sites {unknown}; use {sorted(ENC_SITES)} / {sorted(DEC_SITES)}")
        width = {"enc0": enc_channels[2], "enc1": enc_channels[3], "enc2": enc_channels[4],
                 "dec0": dec_channels[1], "dec1": dec_channels[2], "dec2": dec_channels[3]}
        self.ctx_sites = nn.ModuleDict({s: ctx_builder(width[s]) for s in ctx_where} if ctx_builder else {})

    # ------------------------------------------------------------------ pieces
    def _ctx(self, site: str, feats: torch.Tensor, coords: torch.Tensor, scale: int, info: dict | None):
        if site not in self.ctx_sites:
            return feats
        B = info["bitdepth"] if info else 16
        level = LevelInfo(coords=coords.int(), bitdepth=B - scale, total_bitdepth=B,
                          posq=info.get("posq") if info else None)
        return self.ctx_sites[site](feats, level)

    def encode(self, coords0: torch.Tensor, info: dict | None = None) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """coords0 (N, 3) voxels of scale 0 -> [(c3, y), (c2, f2), (c1, f1)] (each in Morton order)."""
        e = self.encoder
        x = sparse(coords0, torch.ones((coords0.shape[0], 1), device=coords0.device))
        f = F.relu(e.conv0(x).feats)
        out = []
        c = coords0
        for i, site in enumerate(("enc0", "enc1", "enc2")):
            c, f = getattr(e, f"down{i}")(c, f)
            t = getattr(e, f"block{i}")(sparse(c, F.relu(f)))
            f = self._ctx(site, t.feats, c, i + 1, info)
            out.append((c, f))
            if i < 2:
                f = F.relu(getattr(e, f"conv{i + 1}")(_like(t, f)).feats)
        y = e.conv3(_like(t, f)).feats
        return [(c, y), out[1], out[0]]

    def decode(self, c3: torch.Tensor, y: torch.Tensor, nums: list[int], gts: list | None = None,
               info: dict | None = None):
        """Upsample 3 times; returns ([(candidates, logits) per stage], reconstructed coords of scale 0)."""
        d = self.decoder
        c, f = c3, y
        stages = []
        for i, site in enumerate(("dec0", "dec1", "dec2")):
            c, f = getattr(d, f"up{i}")(c, f)
            t = sparse(c, F.relu(f))
            t = _like(t, F.relu(getattr(d, f"conv{i}")(t).feats))
            t = getattr(d, f"block{i}")(t)
            f = self._ctx(site, t.feats, c, 2 - i, info)
            logits = getattr(d, f"conv{i}_cls")(_like(t, f)).feats.squeeze(1)
            stages.append((c, logits))
            keep = torch.zeros(logits.shape[0], dtype=torch.bool, device=logits.device)
            keep[torch.topk(logits.detach().float(), min(int(nums[i]), logits.shape[0])).indices] = True
            if gts is not None and gts[i] is not None:
                keep |= isin(c, gts[i])
            c, f = c[keep], f[keep]
        return stages, c

    def latent_code(self, y: torch.Tensor, c3: torch.Tensor, mode: str | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantised latent and its likelihood under the configured prior (mode: "noise" in training, "round")."""
        if self.latent_prior == "factorized":
            return self.entropy_bottleneck(y, mode)
        return self.skeleton_prior(y, c3, mode)

    def forward(self, coords0: torch.Tensor, info: dict | None = None, training: bool = True) -> dict:
        (c3, y), (c2, _), (c1, _) = self.encode(coords0, info)
        y_hat, lik = self.latent_code(y, c3, "noise" if training else "round")
        gts = [c2, c1, coords0]
        stages, rec = self.decode(c3, y_hat, [len(g) for g in gts], gts if training else None, info)
        return dict(stages=stages, gts=gts, likelihood=lik, latent=y_hat, coarse=c3, rec=rec)


def stage_bce_bits(stages, gts) -> list[torch.Tensor]:
    """Upstream loss terms: per stage, mean binary cross-entropy (bits) of the occupancy logits of all candidates."""
    out = []
    for (cand, logits), gt in zip(stages, gts):
        target = isin(cand, gt).to(logits.dtype)
        out.append(F.binary_cross_entropy_with_logits(logits.float(), target.float()) / math.log(2.0))
    return out


def load_official_pcgcv2(model: PCGCv2, path: str) -> None:
    """Official PCGCv2 checkpoint (MinkowskiEngine) -> this port. Upstream also stores the last entropy-model
    parameters under a second name (matrix / bias / factor); they must equal _matrices.3 / _biases.3 / _factors.3."""
    sd = torch.load(path, map_location="cpu", weights_only=True)["model"]
    dup = {"entropy_bottleneck.matrix": "entropy_bottleneck._matrices.3",
           "entropy_bottleneck.bias": "entropy_bottleneck._biases.3",
           "entropy_bottleneck.factor": "entropy_bottleneck._factors.3"}
    own = model.state_dict()
    for k, v in sd.items():
        if k in dup:
            if not torch.equal(v, sd[dup[k]]):
                raise ValueError(f"{k} differs from {dup[k]}")
            continue
        if k not in own:
            raise KeyError(f"unexpected key in the official checkpoint: {k}")
        own[k] = v.reshape(own[k].shape).to(own[k].dtype)
    missing = [k for k in own if k not in sd and not k.startswith("ctx_")]
    if missing:
        raise KeyError(f"official checkpoint lacks {missing[:4]}")
    model.load_state_dict(own)
