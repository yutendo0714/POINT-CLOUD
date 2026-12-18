#!/usr/bin/env bash
# HB-175 dev decision (2026-12-19, ANA-0024 section 4.9; ADR-0018): EXP-0247 (0236 + the chain heads' azimuth offsets,
# r_ref 10 m) against 0236, from real bytes on the same dev frames (08 every 800th, 5 frames x 5 rates, lead 6, the
# first frame per rate decoded): the estimate leaves out the offsets' bits and counts an escape as 16 bits, so the
# decision uses the codec. Both with the codec setting decided on dev (HB-176 edge mode; 0236's run comes from
# ANA_hb176_dev.sh). Runs next to the training and the nuScenes measurement (~1-2 GB of GPU memory each).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
while [ ! -f outputs/runs/EXP-0247/eval_final.json ] || [ ! -f outputs/runs/EXP-0247/ckpt_final.pt ]; do sleep 120; done
while tmux has-session -t pcc-ana-hb176dev 2>/dev/null; do sleep 60; done
python scripts/lattice/real_codec.py --run EXP-0247 --seqs 08 --stride 800 --frames 5 --posq 4 8 16 32 64 --lead 6 \
  --device cuda --decode-first 1 --kw '{"lat_edge":true}' --out outputs/runs/ANA-0024/hb175_dev_0247_edge.json
python - <<'PY'
import json, numpy as np
a = json.load(open("outputs/runs/ANA-0024/hb176_dev_0236_edge.json"))
b = json.load(open("outputs/runs/ANA-0024/hb175_dev_0247_edge.json"))
for q in (4, 8, 16, 32, 64):
    x = {r["frame"]: r["bpp"] for r in a if r["posq"] == q}
    y = {r["frame"]: r["bpp"] for r in b if r["posq"] == q}
    fr = sorted(set(x) & set(y))
    print(f"posQ {q}: 0236 {np.mean([x[f] for f in fr]):.4f} -> 0247 {np.mean([y[f] for f in fr]):.4f} bpp "
          f"({(np.mean([y[f] for f in fr]) / np.mean([x[f] for f in fr]) - 1) * 100:+.2f}%, {len(fr)} frames), "
          f"lossless {[r['lossless'] for r in b if r['posq'] == q and r['lossless'] is not None]}")
PY
