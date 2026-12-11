#!/usr/bin/env bash
# After EXP-0196 (nuScenes lattice, 2026-12-11): the val comparisons (ADR-0016: decisions on val, test once later).
# 1. the voxel-lossless table against the nuScenes baselines (estimates; AnyPcc + cone and the fine-tuned AnyPcc later)
# 2. Spindle's condition (HB-122, ANA-0021): posQ 16 / 23 voxels (estimates + coded steps + order-restoration bits)
# 3. the ray mode with the real coder on every 60th val keyframe (CPU)
set -e
python scripts/analysis/rate_switch_nusc.py --split val --lattice EXP-0196 --lattice-tag final \
    --base "AnyPcc official=outputs/runs/EXP-0197v/per_frame.json" \
           "ELiC official=outputs/runs/EXP-0201ov/per_frame.csv" "ELiC retrained=outputs/runs/EXP-0201av/per_frame.csv"
python scripts/analysis/spindle_protocol.py --run EXP-0196 --dataset nuscenes --split val --stride 20 --posq 16 23 \
    --device cuda --out outputs/runs/HB-122/nusc_val301_0196.json
nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/analysis/spindle_protocol.py --run EXP-0196 \
    --dataset nuscenes --split val --stride 60 --posq 16 --skip-est --roundtrip 1000 --decode-first 2 --device cpu \
    --ray-tau 0.02 --out outputs/runs/HB-122/nusc_val_ray_0196.json
