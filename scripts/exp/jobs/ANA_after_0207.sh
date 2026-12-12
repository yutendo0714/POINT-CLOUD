#!/usr/bin/env bash
# After EXP-0207 (2026-12-12): nuScenes, ADR-0016 / ADR-0017.
# 1. val (decisions): the ray mode with 0205 and with 0207 on every 60th val keyframe (real coder).
# 2. test (once): the voxel-lossless table (lattice 0205 evaluated on the 301 test keyframes; octree 0199 real; the
#    baselines' test values) and the 2 cm condition with the better model of step 1 on all 301 test keyframes.
set -e
P="nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/analysis/spindle_protocol.py --dataset nuscenes --posq 16 --skip-est --roundtrip 1000 --device cpu --ray-tau 0.02"
for run in EXP-0205 EXP-0207; do
  $P --run $run --split val --stride 60 --decode-first 1 --out outputs/runs/HB-122/nusc_val_ray_${run}.json &
done
wait
best=$(python - <<'PY'
import json, numpy as np
m = {r: np.mean([x["real_q16"]["bpp"] for x in json.load(open(f"outputs/runs/HB-122/nusc_val_ray_{r}.json"))["rows"]])
     for r in ("EXP-0205", "EXP-0207")}
print(min(m, key=m.get))
PY
)
echo "val ray mode: the better model is $best"
python scripts/lattice/train_lattice.py configs/lattice/EXP-0205_lattice_nusc_combo.yaml --eval-only --no-wandb \
    --set data.val_split=test --eval-tag test
python scripts/analysis/rate_switch_nusc.py --split test --lattice EXP-0205 --lattice-tag test \
    --octree outputs/runs/EXP-0199r/per_frame.json --octree-is-real \
    --base "AnyPcc official=outputs/runs/EXP-0197t/per_frame.json" "AnyPcc retrained=outputs/runs/EXP-0198t/per_frame.json" \
           "ELiC official=outputs/runs/EXP-0201ot/per_frame.csv" "ELiC retrained=outputs/runs/EXP-0201at/per_frame.csv"
for k in 0 1; do
  $P --run $best --split test --stride 20 --part $k/2 --decode-first 1 --out outputs/runs/HB-122/nusc_test_ray_${best}_part$k.json &
done
wait
