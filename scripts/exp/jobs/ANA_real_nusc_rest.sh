#!/usr/bin/env bash
# ANA_real_nusc.sh after its first run (2026-12-19): the rest in parallel - 0230 on val with the codec setting (GPU, one
# process) and 0205 on test in three shards of the 31 keyframes (every 200th; 11 / 10 / 10, one frame per rate and shard
# decoded and compared = 3 per rate as before), merged. 04:05: the 0205 shards on the CPU (nice, one thread each) - the
# untiled 0205 (with its base model EXP-0196 for the neighbours' surprise, two networks per step, ~1,800 steps) took
# ~8 min per frame on the GPU shared with a training run and three other codec processes, and 102 + 53 s on one CPU
# thread. Same settings as ANA_real_nusc.sh otherwise.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
CODEC_KW=${CODEC_KW:-'{"lat_edge":true}'}
mkdir -p outputs/runs/EXP-0205
python scripts/lattice/real_codec.py --run EXP-0230 --dataset nuscenes --seqs val --stride 200 --frames 1000 \
  --posq 4 8 16 32 64 --lead 6 --device cuda --free --decode-first 3 --kw "$CODEC_KW" \
  --out outputs/runs/EXP-0230/real_val31_free_gpu.json > outputs/runs/EXP-0230/real_val31_free_gpu.log 2>&1 &
pids=($!)
OFF=(0 11 21); NF=(11 10 10)
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES= nice -n 19 python scripts/lattice/real_codec.py --run EXP-0205 --dataset nuscenes --seqs test \
    --stride 200 --offset ${OFF[$i]} --frames ${NF[$i]} --posq 4 8 16 32 64 --free --decode-first 1 --kw "$CODEC_KW" \
    --out outputs/runs/EXP-0205/real_test31_free_cpu_s$i.json > outputs/runs/EXP-0205/real_test31_free_cpu_s$i.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
python - <<'PY'
import json
rows = []
for i in range(3):
    rows += json.load(open(f"outputs/runs/EXP-0205/real_test31_free_cpu_s{i}.json"))
assert len({(x["frame"], x["posq"]) for x in rows}) == len(rows) == 155, len(rows)
assert all(x["lossless"] in (True, None) for x in rows) and sum(x["lossless"] is True for x in rows) == 15
json.dump(rows, open("outputs/runs/EXP-0205/real_test31_free_cpu.json", "w"), indent=1)
v = json.load(open("outputs/runs/EXP-0230/real_val31_free_gpu.json"))
assert len(v) == 155 and all(x["lossless"] in (True, None) for x in v)
print("merged", len(rows), "rows; 0230 edge", len(v), "rows")
PY
