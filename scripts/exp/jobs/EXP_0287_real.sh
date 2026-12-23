#!/usr/bin/env bash
# EXP-0287 (HB-221, split: ray) evaluation, fixed before in docs/experiments/EXP-0287_split_ray_dev.md: real bytes with
# form C (--free + lat_canon 2) on EXP-0286's 6 dev frames x 5 rates (C decodes each rate's first frame), against
# 0255's form-C rows (outputs/runs/EXP-0286/C_*.json). Waits for 0287's final checkpoint and its queue session to end.
# CPU, 3 sessions, 1 thread each, nice 19.
cd /workspace/POINT-CLOUD
while [ ! -f outputs/runs/EXP-0287/ckpt_final.pt ] || tmux has-session -t '=pcc-exp-exp-0287-lat' 2>/dev/null; do
  sleep 120
done
KWC='{"lat_edge":true,"lat_canon":2,"hdr_table":"kitti_hdl64_h026","sectors":8,"bands":[8,16,24,32,40,48,56]}'
OUT=outputs/runs/EXP-0287
ts=$(date +%Y%m%d_%H%M%S)
i=0
for Q in "4 8" "16 32" "64"; do
  i=$((i + 1))
  tag=q${Q// /_}
  scripts/tmux/launch.sh pcc-ana-0287real$i outputs/logs/analysis/exp0287real_${tag}_${ts}.log bash -c "
    source env/activate.sh && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    nice -n 19 python scripts/lattice/real_codec.py --run EXP-0287 --seqs 08 --frames 6 --stride 700 --offset 0 \
      --posq $Q --free --device cpu --kw '$KWC' --decode-first 1 --out $OUT/real_C_${tag}.json"
  sleep 1
done
