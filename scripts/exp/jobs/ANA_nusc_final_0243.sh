#!/usr/bin/env bash
# nuScenes final confirmation of the inter lattice EXP-0243 (2026-12-21; ADR-0016 / ADR-0018: decided on val - 0243 over
# 0205 by -7.9..-19.8%, the codec settings lat_edge (0230 on val), the compact header nusc_hdl32 (HB-194 on val) and the
# previous sweep's masks (HB-208, LATM, on val) - test used once for this configuration; nothing is selected here).
#   1. the estimate on the 301 test keyframes (every 20th; the 20 Hz stream: the previous sweep, 0.05 s), CPU;
#   2. real bytes on the 31 test keyframes of the 0205 record (every 200th) x 5 rates with the codec settings, three
#      shards on the CPU, the first frame per shard and rate decoded (3 per rate, lossless check);
#   0205's record (lat_edge, raw header) is put on the same header by the exact per-frame sizes
#   (header_compact_dev.py --set nusctest200: -0.0421 bpp on average); its estimate on test is eval_test.json.
# CPU only (nice; the GPU runs the queue and my HB-207 pair). Waits for the val real-byte check and the 2 Hz analysis.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export MKL_NUM_THREADS=1
KW='{"lat_edge":true,"hdr_table":"nusc_hdl32"}'
while tmux has-session -t '=pcc-ana-realnusc1221' 2>/dev/null || tmux has-session -t '=pcc-ana-prevkey0243' 2>/dev/null; do
  sleep 60
done
date
OUT=outputs/runs/EXP-0243
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 python scripts/lattice/train_lattice.py \
  configs/lattice/EXP-0243_lattice_nusc_inter.yaml --eval-only --eval-tag test --device cpu --set data.val_split=test \
  > $OUT/eval_test.log 2>&1 &
pids=($!)
OFF=(0 11 21); NF=(11 10 10)
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 python scripts/lattice/real_codec.py --run EXP-0243 --dataset nuscenes \
    --seqs test --stride 200 --offset ${OFF[$i]} --frames ${NF[$i]} --posq 4 8 16 32 64 --free --decode-first 1 \
    --kw "$KW" --mask-prev --out $OUT/real_test31_final_cpu_s$i.json > $OUT/real_test31_final_cpu_s$i.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
python - <<'PY'
import json
rows = []
for i in range(3):
    rows += json.load(open(f"outputs/runs/EXP-0243/real_test31_final_cpu_s{i}.json"))
assert len({(x["frame"], x["posq"]) for x in rows}) == len(rows) == 155, len(rows)
assert all(x["lossless"] in (True, None) for x in rows) and sum(x["lossless"] is True for x in rows) == 15
json.dump(rows, open("outputs/runs/EXP-0243/real_test31_final_cpu.json", "w"), indent=1)
print("merged", len(rows), "rows; LATM on", sum(bool(x.get("latm")) for x in rows), "rows")
PY
date
