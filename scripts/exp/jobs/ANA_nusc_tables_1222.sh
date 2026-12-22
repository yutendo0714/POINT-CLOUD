#!/usr/bin/env bash
# The nuScenes test table's aggregation command, recorded (2026-12-22, ANA-0029 section 4.1: the review asked for the
# commands next to the tables). (1) --legacy reproduces outputs/runs/EXP-0243/final_table_test.txt exactly (checked
# 2026-12-22: the octree column was the estimate EXP-0199t + 152 bytes of side information; it is never chosen).
# (2) The default (fixed) aggregation: the real / estimate ratio scales the estimated range + lateral bits only, the
# exact steps and header are added unscaled, one byte per frame for the choice over the frame's own points, and the
# octree column from its real bitstreams (EXP-0199r).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
COMMON=(--split test --lattice EXP-0243 --lattice-tag test --side-tag _inter
        --real outputs/runs/EXP-0243/real_test31_final_cpu.json
        --lattice-alt EXP-0205:test:_intra:outputs/runs/EXP-0205/real_test31_free_cpu.json
        --base "AnyPcc official=outputs/runs/EXP-0197t/per_frame.json" "AnyPcc retrained=outputs/runs/EXP-0198t/per_frame.json"
               "ELiC official=outputs/runs/EXP-0201ot/per_frame.csv" "ELiC retrained=outputs/runs/EXP-0201at/per_frame.csv")
python scripts/analysis/rate_switch_nusc.py "${COMMON[@]}" --octree outputs/runs/EXP-0199t/per_frame.json --legacy \
  > outputs/runs/EXP-0243/final_table_test_legacy_repro.txt
diff <(head -40 outputs/runs/EXP-0243/final_table_test.txt) <(head -40 outputs/runs/EXP-0243/final_table_test_legacy_repro.txt) \
  && echo "legacy: reproduced"
python scripts/analysis/rate_switch_nusc.py "${COMMON[@]}" --octree outputs/runs/EXP-0199r/per_frame.json --octree-is-real \
  > outputs/runs/EXP-0243/final_table_test_v2.txt
cat outputs/runs/EXP-0243/final_table_test_v2.txt
