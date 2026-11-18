#!/usr/bin/env bash
# Kick off the dev ladder (EXP-0002..0008) + M1/M2 evaluations once SemanticKITTI is extracted.
#   scripts/tmux/launch.sh pcc-start outputs/logs/exp/start_dev_ladder.log scripts/exp/start_dev_ladder.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source env/activate.sh
E=configs/experiments

until [ -f /dpl/semantickitti/.extracted ]; do sleep 30; done
scripts/data/link_datasets.sh

if [ ! -f outputs/runs/BOE-dev/Centers_5.npy ]; then
  python scripts/compute_boe_centers.py --seqs dev_train --stride 10 --K 5 --out outputs/runs/BOE-dev/Centers_5.npy
fi

# three training queues sharing the GPU (balanced by expected run time)
scripts/tmux/launch.sh pcc-q1 outputs/logs/exp/queue1.log scripts/exp/run_queue.sh \
  $E/EXP-0002_dev_A_elic.yaml $E/EXP-0008_dev_P_spherical_pe.yaml $E/EXP-0005_dev_C2_feature_degree.yaml
scripts/tmux/launch.sh pcc-q2 outputs/logs/exp/queue2.log scripts/exp/run_queue.sh \
  $E/EXP-0003_dev_B_knn.yaml $E/EXP-0006_dev_C3_parentbits_degree.yaml
scripts/tmux/launch.sh pcc-q3 outputs/logs/exp/queue3.log scripts/exp/run_queue.sh \
  $E/EXP-0004_dev_C1_scan_cos.yaml $E/EXP-0007_dev_D_range_degree.yaml

# M1: official weights on the test split (every 10th scan, all rates); M2: diagnostics on a test subset
python scripts/eval/eval_rate.py --exp-id EXP-0009 --official SemanticKITTI --seqs test --stride 10
python scripts/analysis/elic_bit_diagnostics.py \
  --files $(python - <<'EOF'
import sys; sys.path.insert(0, "src")
from pcc.data import lidar
print(" ".join(lidar.semantickitti_files("data/semantickitti", lidar.KITTI_TEST, 200)))
EOF
) --posq 4 16 --out outputs/runs/ANA-0003/kitti_test_stride200
echo "[start] all launched / evaluations done $(date -Is)"
