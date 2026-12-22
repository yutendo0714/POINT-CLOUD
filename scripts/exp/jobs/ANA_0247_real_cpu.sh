#!/usr/bin/env bash
# The EXP-0247 decision (HB-175, the chain heads' azimuth offsets) by the criterion rewritten on 2026-12-22 16h before
# the result (docs/experiments/EXP-0246-0247_dev_grid_heads.md): 0236 and 0247 real bytes on 08 every 200th scan (21
# frames) x 5 rates, the encoder's choices (--free), the edge escape and the compact header for both, 0247 with its
# offsets' side information in the stream; 3 decodes per rate per run (the first frame of each shard). Adopt if the
# geometric mean over the rates of the ratio of the mean bytes is <= -0.2% and at every rate >= 80% of the frames are
# lower. Then the per-position breakdown (chain_head_breakdown.py, report only).
# On the CPU (3 shards, nice, one thread each), so that it does not need my GPU slot (2026-12-22 20:40: replaces the
# outdated waiter ANA_hb175_dev.sh of 12-19, which used 5 frames without the compact header).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
while [ ! -f outputs/runs/EXP-0247/eval_final.json ] || [ ! -f outputs/runs/EXP-0247/ckpt_final.pt ]; do sleep 300; done
date
OUT=outputs/runs/ANA-0024
KW='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}'
for r in EXP-0236 EXP-0247; do
  pids=()
  for o in 0 200 400; do
    nice -n 19 python scripts/lattice/real_codec.py --run $r --seqs 08 --stride 600 --offset $o --frames 7 \
      --posq 4 8 16 32 64 --free --lead 6 --device cpu --kw "$KW" --decode-first 1 \
      --out $OUT/hb175_real_${r}_o$o.json > $OUT/hb175_real_${r}_o$o.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  date
done
python - <<'PY'
import json, numpy as np
OUT = "outputs/runs/ANA-0024"
load = lambda r: [x for o in (0, 200, 400) for x in json.load(open(f"{OUT}/hb175_real_{r}_o{o}.json"))]   # noqa: E731
a, b = load("EXP-0236"), load("EXP-0247")
ka = {(x["frame"], x["posq"]): x for x in a}
ratios, lower_all, res = [], True, {}
for q in (4.0, 8.0, 16.0, 32.0, 64.0):
    pairs = [(ka[(x["frame"], q)], x) for x in b if x["posq"] == q and (x["frame"], q) in ka]
    ya = np.array([p[0]["bpp"] for p in pairs]); yb = np.array([p[1]["bpp"] for p in pairs])
    lower = float((yb < ya).mean()); lower_all &= lower >= 0.8
    ratios.append(yb.mean() / ya.mean())
    dec = [p[1]["lossless"] for p in pairs if p[1]["lossless"] is not None] + [p[0]["lossless"] for p in pairs if p[0]["lossless"] is not None]
    res[q] = dict(n=len(pairs), ref=float(ya.mean()), run=float(yb.mean()), change=float(100 * (yb.mean() / ya.mean() - 1)),
                  lower=lower, decoded=len(dec), lossless=all(dec))
    print(f"posQ {q:g}: 0236 {ya.mean():.4f} -> 0247 {yb.mean():.4f} bpp ({res[q]['change']:+.2f}%), lower on {lower:.0%} "
          f"of {len(pairs)} frames; decoded {len(dec)}, lossless {all(dec)}")
bd = float(100 * (np.exp(np.mean(np.log(ratios))) - 1))
adopt = bd <= -0.2 and lower_all
print(f"geometric mean {bd:+.2f}% -> {'ADOPT (then confirm on the 0255 line)' if adopt else 'NOT ADOPTED'}")
json.dump(dict(rates={f"{q:g}": v for q, v in res.items()}, bd=bd, adopt=adopt), open(f"{OUT}/hb175_real_decision.json", "w"), indent=1)
PY
nice -n 19 env OMP_NUM_THREADS=2 python scripts/analysis/chain_head_breakdown.py --ref EXP-0236 --run EXP-0247 \
  --out $OUT/hb175_breakdown.json > $OUT/hb175_breakdown.log 2>&1 || echo "breakdown: error"
date
