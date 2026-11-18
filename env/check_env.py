"""Sanity check of the research environment (GPU, TorchSparse, ELiC upstream import).

Usage: source env/activate.sh && python env/check_env.py
"""
import importlib
import platform
import sys

import torch


def main() -> int:
    print(f"python      {platform.python_version()}  ({sys.executable})")
    print(f"torch       {torch.__version__}  cuda={torch.version.cuda}  available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available")
        return 1
    print(f"gpu         {torch.cuda.get_device_name(0)}  cc={torch.cuda.get_device_capability(0)}")

    for mod in ("torchsparse", "torchac", "open3d", "numpy", "scipy", "wandb", "torch_scatter", "torch_cluster"):
        try:
            m = importlib.import_module(mod)
            print(f"{mod:12s}{getattr(m, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001 - report every failure
            print(f"{mod:12s}MISSING ({exc.__class__.__name__}: {exc})")

    # A tiny sparse convolution on the GPU (exercises the compiled TorchSparse kernels).
    from torchsparse import SparseTensor
    from torchsparse import nn as spnn

    coords = torch.unique(torch.randint(0, 64, (2048, 3), device="cuda", dtype=torch.int32), dim=0)
    coords = torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1)  # [batch, x, y, z]
    x = SparseTensor(coords=coords, feats=torch.ones(coords.shape[0], 4, device="cuda"))
    conv = spnn.Conv3d(4, 8, 3).cuda()
    y = conv(x)
    torch.cuda.synchronize()
    print(f"sparse conv ok: {tuple(x.feats.shape)} -> {tuple(y.feats.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
