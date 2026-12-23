#!/usr/bin/env bash
# EXP-0286 form D (HB-221 mode 2 + chord threshold 0.2 posQ, 2026-12-24 07h): --free + lat_canon 2 + lat_canon_tau 0.2 (own
# segment with dv = 0) with 0255 on the same 6 dev frames x 5 rates as A / B; decodes each rate's first frame. Criteria
# as B's, fixed before (EXP-0286 doc). Three sessions, 1 thread each, nice 19.
cd /workspace/POINT-CLOUD
KWD='{"lat_edge":true,"lat_canon":2,"lat_canon_tau":0.2,"hdr_table":"kitti_hdl64_h026","sectors":8,"bands":[8,16,24,32,40,48,56]}'
OUT=outputs/runs/EXP-0286
ts=$(date +%Y%m%d_%H%M%S)
i=0
for Q in "4 8" "16 32" "64"; do
  i=$((i + 1))
  tag=q${Q// /_}
  scripts/tmux/launch.sh pcc-ana-canonD$i outputs/logs/analysis/exp0286D_${tag}_${ts}.log bash -c "
    source env/activate.sh && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    nice -n 19 python scripts/lattice/real_codec.py --run EXP-0255 --seqs 08 --frames 6 --stride 700 --offset 0 \
      --posq $Q --free --device cpu --kw '$KWD' --decode-first 1 --out $OUT/D_${tag}.json"
  sleep 1
done
