#!/usr/bin/env bash
# EXP-0170 rerun (2026-12-09): AnyPcc's official KITTI checkpoint on the 413 test frames, 5 rates, with the reference code
# (src; AnyPcc-Fast is not lossless with our torch / torchsparse build), voxels de-duplicated on our offset grid (the
# first run hit a device-side assert from duplicate voxels; the base layer's coordinates must be non-negative).
python scripts/eval/anypcc_eval.py --exp-id EXP-0170 --seqs test --stride 50 --posq 4 8 16 32 64 --check 5 --tag test413
