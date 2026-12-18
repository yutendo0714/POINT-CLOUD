#!/usr/bin/env bash
# ANA-0024 check B on KITTI-360 (2026-12-18): the final tables' octree (intra 0202, inter 0203) on the 828 KITTI-360
# frames with the side information written in front of each stream (pcc.anypcc.side; the reference = the previous
# scan's voxel set), for the final round after HB-170. The octree models are fixed (no selection); EXP-0202k / 0203k
# had floats + assumed bytes. After the 0238 real-codec check (one GPU job next to the training queue).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
while tmux has-session -t pcc-ana-real238 2>/dev/null; do sleep 60; done
python scripts/anypcc/real_cone.py --exp-id EXP-0202wk --weights outputs/runs/EXP-0202/model_final.pt --cone-max-mm 512 \
  --dataset kitti360 --split all --stride 10 --check 5 --write-side
python scripts/anypcc/real_cone.py --exp-id EXP-0203wk --weights outputs/runs/EXP-0203/model_final.pt --cone-max-mm 512 \
  --prev both --dataset kitti360 --split all --stride 10 --check 5 --write-side
