#!/usr/bin/env bash
# EXP-0170 rerun (2026-12-09): AnyPcc (reference code src; src_fast is not lossless with our torch / torchsparse) on
# on our grid before the coder (the first run hit a device-side assert from duplicate voxels).
python scripts/eval/anypcc_eval.py --exp-id EXP-0170 --seqs test --stride 50 --posq 4 8 16 32 64 --check 5 --tag test413
