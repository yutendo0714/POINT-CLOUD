#!/usr/bin/env bash
# HB-199 / HB-200 in the final round (ANA-0024 4.22 / 4.23; procedure fixed 2026-12-20 01:05 / 02:20, before any test
# value): as each final's checkpoint and test evaluation appear, on the GPU next to the queue's training (one job of
# mine at a time): the per-(laser, azimuth bin) bits on test 413 / KITTI-360 828 (the step counts reused after the
# first run: they depend on the data and h_off only), the per-frame choice (one L; 16 sectors by the DP with lambda 45;
# the octree framing 300 B) and its recomputation on the actual subsets, posQ 32 / 64. Octree: 0202 for the intra
# finals, 0203 with the previous scan for the inter ones (estimates from ANA_hb199_final_octree.sh).
# Final confirmation data (ADR-0018): computed for the final tables only - the table output goes to files, not looked at.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
OUT=outputs/runs/ANA-HB199
OCT_DONE=outputs/logs/analysis/hb200_real_then_octree_20261220_020711.status
ready() { [ -f outputs/runs/$1/eval_final.json ] && [ -f outputs/runs/$1/ckpt_final.pt ]; }
declare -A CFG=([EXP-0257]=EXP-0257_lattice_test_f1_msg_hoff.yaml [EXP-0258]=EXP-0258_lattice_test_f2_msg_hoff.yaml
                [EXP-0259]=EXP-0259_lattice_test_f3_msg_hoff.yaml [EXP-0260]=EXP-0260_lattice_test_f4_msg_hoff.yaml)
declare -A OCT=([EXP-0257]=EXP-0202 [EXP-0258]=EXP-0202 [EXP-0259]=EXP-0203 [EXP-0260]=EXP-0203)
declare -A PREV=([EXP-0257]="" [EXP-0258]="" [EXP-0259]="--prev both" [EXP-0260]="--prev both")
FIRST=""
pending="EXP-0257 EXP-0259 EXP-0258 EXP-0260"
while [ -n "$pending" ]; do
  next=""
  for r in $pending; do if ready $r; then next=$r; break; fi; done
  if [ -z "$next" ]; then sleep 300; continue; fi
  r=$next
  while [ ! -f $OCT_DONE ]; do sleep 60; done
  for ds in test kitti360; do
    date; echo "== $r $ds"
    sa=""
    [ -n "$FIRST" ] && sa="--steps-from sec_lattice_${FIRST}_${ds}.json"
    nice -n 19 python scripts/analysis/laser_split_sectors.py lattice --run $r --config ${CFG[$r]} --dataset $ds \
      --posq 32 64 --device cuda $sa
    CUDA_VISIBLE_DEVICES= nice -n 19 python scripts/analysis/laser_split_sectors.py table --run $r --dataset $ds \
      --octree ${OCT[$r]} --posq 32 64 --lam 45 --oct-framing 300 --tag _lam45_fr300 > $OUT/table_${r}_${ds}.txt
    nice -n 19 python scripts/analysis/laser_split_sectors.py exact --run $r --config ${CFG[$r]} --dataset $ds \
      --posq 32 64 --n-sec 1 16 --lam 45 --oct-framing 300 --tag _lam45_fr300 --device cuda \
      --weights outputs/runs/${OCT[$r]}/model_final.pt ${PREV[$r]} > $OUT/exact_${r}_${ds}.log 2>&1
  done
  FIRST=${FIRST:-$r}
  pending=$(echo $pending | tr ' ' '\n' | grep -vx "$r" | tr '\n' ' ' | sed 's/ *$//')
done
date
