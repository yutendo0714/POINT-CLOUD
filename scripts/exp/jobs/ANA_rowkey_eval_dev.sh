#!/usr/bin/env bash
# HB-170 (2026-12-18): the dev models evaluated with the rows-above windows placed by decoded azimuths, without
# retraining (08 every 10th scan, 408 frames; eval_rowkey.json next to eval_final.json): the intra base 0213, its
# geometric-surprise twin 0223, the tiled 0217, the inter 0220 / 0225 (does the previous scan's gain shrink when the
# rows above are right?). Started after the inter octree run (one GPU job next to the training queue).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
while tmux has-session -t pcc-ana-octinter 2>/dev/null; do sleep 60; done
for r in EXP-0213 EXP-0223 EXP-0217 EXP-0220 EXP-0225; do
  cfg=$(ls configs/lattice/${r}_*.yaml)
  python scripts/lattice/train_lattice.py $cfg --eval-only --no-wandb --eval-tag rowkey --set model.row_key=decoded
done
