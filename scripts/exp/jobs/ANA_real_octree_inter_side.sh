#!/usr/bin/env bash
# ANA-0024 check B / C (2026-12-18): the table's inter octree (EXP-0203, AnyPcc + cone 512 + the previous scan, both
# cues) with its side information written in front of each stream (pcc.anypcc.side: motion, cones, the relative pose -
# ICP on 11-21 - and the previous frame's side state) and the reference = the previous scan's voxel set at this posQ;
# the 413 test frames x 5 rates, the first 5 frames per rate decoded and compared. Pair: EXP-0203r (floats + the
# assumed 304 bytes). (The lattice F2 real-byte table, started in ANA_real_tables_f2.sh, was stopped after 6 frames:
# too slow next to the training, and HB-170 changes the lattice models; it is redone for the final configurations.)
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
python scripts/anypcc/real_cone.py --exp-id EXP-0203w --weights outputs/runs/EXP-0203/model_final.pt --cone-max-mm 512 \
  --prev both --stride 50 --check 5 --write-side
