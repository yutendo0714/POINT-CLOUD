#!/usr/bin/env bash
# EXP-0162i (2026-12-09): the inter lattice model 0162 on the dev validation with the encoder's ICP relative poses
# (PCC_POSES=est) instead of the ground truth - the cost of the real side information (eval_icp.json; the ground-truth
# result is eval_final.json: 6.926 / 4.377 / 2.557).
PCC_POSES=est PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/lattice/train_lattice.py configs/lattice/EXP-0162_lattice_combo_temporal_lateral_kalman.yaml --eval-only --eval-tag icp
