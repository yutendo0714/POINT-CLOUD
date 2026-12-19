#!/usr/bin/env bash
# HB-181 (2026-12-19, EXP-0249's criterion: "the codec's extra step computation - the message-free mixture - timed"):
# real bitstreams of 0249 (messages) on the same 3 dev frames of 08 (every 1400th) x 5 rates as ANA_hb192_real.sh's
# 0238 base (the finals' codec settings: encoder choices, edge lateral escapes), CPU, the first frame per rate decoded
# (lossless check); compared with outputs/runs/ANA-HB192/real_0238_base.json (bytes and encode / decode seconds).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python scripts/lattice/real_codec.py --run EXP-0249 --seqs 08 --stride 1400 --frames 3 --posq 4 8 16 32 64 \
  --device cpu --free --decode-first 1 --kw '{"lat_edge":true}' --out outputs/runs/ANA-HB181/real_0249.json
python - <<'PY'
import json, numpy as np
a = json.load(open("outputs/runs/ANA-HB192/real_0238_base.json"))
b = json.load(open("outputs/runs/ANA-HB181/real_0249.json"))
for q in (4, 8, 16, 32, 64):
    x = {r["frame"]: r for r in a if r["posq"] == q}
    y = {r["frame"]: r for r in b if r["posq"] == q}
    fr = sorted(set(x) & set(y))
    bx, by = np.mean([x[f]["bpp"] for f in fr]), np.mean([y[f]["bpp"] for f in fr])
    ex, ey = np.mean([x[f]["enc_s"] for f in fr]), np.mean([y[f]["enc_s"] for f in fr])
    dx = [x[f]["dec_s"] for f in fr if x[f]["dec_s"] is not None]
    dy = [y[f]["dec_s"] for f in fr if y[f]["dec_s"] is not None]
    print(f"posQ {q}: real bpp {bx:.4f} -> {by:.4f} ({(by / bx - 1) * 100:+.2f}%), enc {ex:.0f} -> {ey:.0f} s, "
          f"dec {np.mean(dx):.0f} -> {np.mean(dy):.0f} s, lossless {[y[f]['lossless'] for f in fr if y[f]['lossless'] is not None]}")
PY
