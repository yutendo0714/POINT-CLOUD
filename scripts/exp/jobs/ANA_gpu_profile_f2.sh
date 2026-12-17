#!/usr/bin/env bash
# Where the GPU path's ~22 ms per wavefront step of F2 (0228) goes (2026-12-17, ANA-0023 section 6): cProfile of one
# encode + decode of the dev frame 08 / 002000 at posQ 16 on the GPU path (alone on the GPU). The CUDA work is
# asynchronous, so the waits show up at the synchronising calls (.cpu(), .item()).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
env OMP_NUM_THREADS=1 python -m cProfile -o outputs/runs/ANA-0022/prof_gpu_0228.prof scripts/lattice/real_codec.py \
  --run EXP-0228 --seqs 08 --frames 1 --offset 2000 --posq 16 --lead 6 --device cuda
