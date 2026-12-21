#!/usr/bin/env bash
# HB-154 / EXP-0243 (2026-12-21): the nuScenes inter lattice from real bytes, next to the intra 0205 on the same val
# keyframes (every 600th = 11 of the 301 of the val table; ADR-0016: nuScenes decisions on val, test once later).
# 0243 reads the previous LIDAR_TOP sweep (0.05 s earlier) - real_codec.py now loads it for temporal nuScenes runs -
# sends the relative pose as 6 float32 in the stream, and the decoder gets the previous sweep's voxels at the same
# posQ (the 20 Hz stream is coded at one posQ). Checks: lossless with the previous sweep (2 frames per rate and run),
# real / estimate, and 0243 against 0205 in real bytes on the same frames. CPU only (nice, one thread per process), two
# shards per run; the codec setting as the 0205 test record (HB-176 edge escape).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CODEC_KW=${CODEC_KW:-'{"lat_edge":true}'}
OFF=(0 6); NF=(6 5)
pids=()
for run in EXP-0243 EXP-0205; do
  mkdir -p outputs/runs/$run
  for i in 0 1; do
    CUDA_VISIBLE_DEVICES= nice -n 19 python scripts/lattice/real_codec.py --run $run --dataset nuscenes --seqs val \
      --stride 600 --offset ${OFF[$i]} --frames ${NF[$i]} --posq 4 8 16 32 64 --free --decode-first 1 --kw "$CODEC_KW" \
      --out outputs/runs/$run/real_val11_free_cpu_s$i.json > outputs/runs/$run/real_val11_free_cpu_s$i.log 2>&1 &
    pids+=($!)
  done
done
for p in "${pids[@]}"; do wait $p; done
python - <<'PY'
import json
import numpy as np
R = {}
for run in ("EXP-0243", "EXP-0205"):
    rows = []
    for i in range(2):
        rows += json.load(open(f"outputs/runs/{run}/real_val11_free_cpu_s{i}.json"))
    assert len({(x["frame"], x["posq"]) for x in rows}) == len(rows) == 55, (run, len(rows))
    assert all(x["lossless"] in (True, None) for x in rows) and sum(x["lossless"] is True for x in rows) == 10, run
    json.dump(rows, open(f"outputs/runs/{run}/real_val11_free_cpu.json", "w"), indent=1)
    R[run] = {(x["frame"], x["posq"]): x for x in rows}
for q in (4.0, 8.0, 16.0, 32.0, 64.0):
    ks = sorted(k for k in R["EXP-0243"] if k[1] == q)
    real = {r: np.array([R[r][k]["bpp"] for k in ks]) for r in R}
    est = {r: np.array([R[r][k]["est_range_bpp"] + R[r][k]["est_lateral_bpp"] for k in ks]) for r in R}
    print(f"posQ {q:g}: real 0243 {real['EXP-0243'].mean():.4f} 0205 {real['EXP-0205'].mean():.4f} "
          f"({100 * (real['EXP-0243'].mean() / real['EXP-0205'].mean() - 1):+.2f}%, frames lower "
          f"{int((real['EXP-0243'] < real['EXP-0205']).sum())}/{len(ks)}); est (range + lateral) 0243 "
          f"{est['EXP-0243'].mean():.4f} 0205 {est['EXP-0205'].mean():.4f} "
          f"({100 * (est['EXP-0243'].mean() / est['EXP-0205'].mean() - 1):+.2f}%)")
PY
