#!/usr/bin/env bash
# EXP-0286 inter (HB-221, 2026-12-23 20h): the same comparison on F4's dev form 0256 (tiled inter) - A (--free, the
# current encoder) and C (--free + lat_canon 2) on the same 6 dev frames of 08 x 5 rates; C decodes each rate's first
# frame. Waits until the intra B sessions (pcc-ana-canonreal2 / 3) have ended (CPU). Criteria as the intra C's.
cd /workspace/POINT-CLOUD
while tmux has-session -t '=pcc-ana-canonreal2' 2>/dev/null || tmux has-session -t '=pcc-ana-canonreal3' 2>/dev/null; do
  sleep 60
done
KWA='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026","sectors":8,"bands":[8,16,24,32,40,48,56]}'
KWC='{"lat_edge":true,"lat_canon":2,"hdr_table":"kitti_hdl64_h026","sectors":8,"bands":[8,16,24,32,40,48,56]}'
OUT=outputs/runs/EXP-0286
ts=$(date +%Y%m%d_%H%M%S)
i=0
for Q in "4 8" "16 32" "64"; do
  i=$((i + 1))
  tag=q${Q// /_}
  scripts/tmux/launch.sh pcc-ana-canonI$i outputs/logs/analysis/exp0286I_${tag}_${ts}.log bash -c "
    source env/activate.sh && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    common='--run EXP-0256 --seqs 08 --frames 6 --stride 700 --offset 0 --posq $Q --free --device cpu'
    nice -n 19 python scripts/lattice/real_codec.py \$common --kw '$KWA' --decode-first 0 --out $OUT/IA_${tag}.json &&
    nice -n 19 python scripts/lattice/real_codec.py \$common --kw '$KWC' --decode-first 1 --out $OUT/IC_${tag}.json"
  sleep 1
done
