#!/usr/bin/env bash
# The final confirmation of the round after HB-170 (ADR-0018 stage 4; configurations decided on dev: EXP-0238 for the
# windows, 0236 / 0237 for the speed combinations): the four finals 0239-0242 (trained on 00-10, evaluated once on
# 11-21 at the end of training) also once on KITTI-360 (828 frames, never used for a decision), then the tables
# (final_tables.py --round 1219: the octree with written side information, 0202w / 0203w / 0202wk / 0203wk).
# Waits for the four checkpoints (the queue has no dependencies).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
for r in EXP-0239 EXP-0240 EXP-0241 EXP-0242; do
  while [ ! -f outputs/runs/$r/eval_final.json ]; do sleep 300; done
done
for c in EXP-0239_lattice_test_fast_intra_rowkey EXP-0240_lattice_test_fast_inter_rowkey \
         EXP-0241_lattice_test_combo_center_rowkey EXP-0242_lattice_test_combo_temporal_rows_rowkey; do
  python scripts/lattice/train_lattice.py configs/lattice/$c.yaml --eval-only --no-wandb --eval-tag k360 \
    --set data.val_root=data/kitti360_seq "data.val_seqs=[k3_0003, k3_0007, k3_0010]" data.val_stride=10 \
          data.val_max_frames=100000
done
python scripts/analysis/final_tables.py --round 1219 --out outputs/runs/ANA-0024/final_tables_1219.json
