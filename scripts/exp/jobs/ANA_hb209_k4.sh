#!/usr/bin/env bash
# HB-209's third point (2026-12-23, after the 2 x 2 read "in between"): the 16-laser pair (0251 intra, 0285 inter)
# against the 64-laser pair (0238 / 0274) on dev 08, 408 frames, 5 rates - the same steps as the 2 x 2 with the 64-laser
# side restricted to laser % 4 == 0 on the same points. The reading (support Delta16 >= +2.0, negative <= +1.0) was fixed
# before the result in docs/experiments/EXP-0269-0274_temporal_sparsity.md. Queue "-lat" cmd job right after EXP-0285
# (it needs both checkpoints). Analysis only, no selection.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=4
for r in EXP-0251 EXP-0285; do
  [ -f outputs/runs/$r/ckpt_final.pt ] || { echo "no $r checkpoint - stop"; exit 1; }
done
date
python scripts/analysis/temporal_sparsity_2x2.py --keep 4 --intra32 EXP-0251 --inter32 EXP-0285 --support 2.0 \
  --negative 1.0 --same --device cuda --out outputs/runs/ANA-HB209/sparsity_k4.json
# HB-163 (question A) with the 16-laser point, the same table as 64 / 32 (CPU, reads the cached steps and G-PCC)
python scripts/analysis/sparsity_table.py --out outputs/runs/ANA-HB163/table.json
date
