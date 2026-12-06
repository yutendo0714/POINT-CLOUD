"""Benchmark one training step (AMP fwd+bwd+Adam) and inference forward for model variants.

  python scripts/analysis/bench_train_step.py third_party/ELiCv1/data/SemanticKITTIExample/sample_0001.ply
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pcc.engine.evaluate import frame_bxyz  # noqa: E402
from pcc.models.factory import build_model  # noqa: E402

VARIANTS = {
    "A_elic": None,
    "B_knn_uniform": dict(select="dist", degree="uniform"),
    "C1_scan_cos": dict(select="cos", degree="uniform"),
    "C2_scan_cos_feature": dict(select="cos", degree="feature"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--posq", type=float, default=4)
    ap.add_argument("--k-mean", type=float, default=12)
    ap.add_argument("--min-bitdepth", type=int, default=11)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    bxyz = frame_bxyz(args.file, args.posq, False, "cuda")
    print(f"points={bxyz.shape[0]}  posQ={args.posq}  k_mean={args.k_mean}  min_bitdepth={args.min_bitdepth}")
    for name, ctx in VARIANTS.items():
        mcfg = dict(channels=32, kernel_size=3, K=5)
        if ctx is not None:
            mcfg["ctx"] = dict(name="gfa3d", min_bitdepth=args.min_bitdepth, k_mean=args.k_mean, **ctx)
        model = build_model(mcfg).cuda().train()
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        scaler = torch.cuda.amp.GradScaler()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for it in range(args.iters + 2):
            torch.cuda.synchronize()
            t = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(bxyz, posq=args.posq)["bpp"]
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            if it >= 2:
                times.append(time.time() - t)
        mem = torch.cuda.max_memory_allocated() / 2**30
        model.eval()
        with torch.no_grad():
            for _ in range(2):
                model(bxyz, posq=args.posq)
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(args.iters):
                model(bxyz, posq=args.posq)
            torch.cuda.synchronize()
            inf = (time.time() - t) / args.iters
        print(f"{name:22s} params={n_params/1e6:6.3f}M  train_step={1000*sum(times)/len(times):7.1f} ms  "
              f"peak_mem={mem:5.2f} GB  fwd_infer={1000*inf:6.1f} ms")
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
