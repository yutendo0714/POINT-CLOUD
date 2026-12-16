#!/usr/bin/env bash
# Final confirmation on KITTI-360 (ADR-0018 stage 4, ANA-0022 6 / 6.1): every method once on the 828 frames (drives
# 0003 / 0007 / 0010 in the KITTI layout, every 10th scan), never used for a decision. From the GPU queue with an ID
# ending in -lat (alone on the GPU). G-PCC (EXP-0226) and the lattice step classes (lat2_k360_828.json) ran on the CPU.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
# 1. the lattice (model estimates per frame): F1 0192, F2 0228, F3' 0227, F4 0229
for c in EXP-0192_lattice_test_combo_center EXP-0228_lattice_test_fast_intra EXP-0227_lattice_test_combo_temporal_rows \
         EXP-0229_lattice_test_fast_inter; do
  python scripts/lattice/train_lattice.py configs/lattice/$c.yaml --eval-only --no-wandb --eval-tag k360 \
    --set data.val_root=data/kitti360_seq "data.val_seqs=[k3_0003, k3_0007, k3_0010]" data.val_stride=10 \
          data.val_max_frames=100000
done
# 2. our octree (AnyPcc + cone 512; intra 0202, inter 0203 with the previous scan), real bitstreams
python scripts/anypcc/real_cone.py --exp-id EXP-0202k --weights outputs/runs/EXP-0202/model_final.pt --cone-max-mm 512 \
  --dataset kitti360 --split all --stride 10
python scripts/anypcc/real_cone.py --exp-id EXP-0203k --weights outputs/runs/EXP-0203/model_final.pt --cone-max-mm 512 \
  --prev both --dataset kitti360 --split all --stride 10
# 3. the official AnyPcc (real bitstreams) and ELiC weights
python scripts/eval/anypcc_eval.py --exp-id EXP-0170k --dataset kitti360 --seqs k3_0003 k3_0007 k3_0010 --stride 10 \
  --posq 4 8 16 32 64 --check 5 --tag k360
python scripts/eval/eval_rate.py --exp-id EXP-0009k --official SemanticKITTI --root data/kitti360_seq --seqs k360 --stride 10
