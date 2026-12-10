#!/usr/bin/env bash
# EXP-0186r (2026-12-10): real bitstreams of AnyPcc + cone + the rendered previous scan (EXP-0186) on the 413 test frames
# (reference coder with the target wrapper; ICP poses on 11-21, +24 bytes of pose per scan that has one). ~6 GB of GPU
# memory: not next to a lattice run.
set -e
python scripts/anypcc/real_cone.py --exp-id EXP-0186r --weights outputs/runs/EXP-0186/model_final.pt --prev render --stride 50
