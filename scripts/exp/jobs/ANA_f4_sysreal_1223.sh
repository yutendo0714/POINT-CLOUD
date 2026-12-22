#!/usr/bin/env bash
# F4 (EXP-0260 + the inter octree 0203, HYB1) on real bytes for every test frame and rate, like F2 (ANA-0026 4.4;
# ANA-0029: "F4 の確かめ"): the round-2 table's own per-frame choices (choice_1220_v2.json, no new selection; the
# decided configuration, ADR-0018), each frame referencing its immediate previous scan as the decoder holds it (ICP
# poses on 11-21, as the tables), every 10th frame (in the test file order) decoded and compared. My GPU slot, after
# the chain in pcc-ana-chain0280 (HYB2 check, the F4 smoke, the cross-device check, EXP-0280 / 0281). Starts only if the
# smoke's 6 rows are all lossless and its lattice rows' bytes equal the round-2 real bytes of the same frames
# (EXP-0260/real_final_s*.json) - otherwise it stops and the difference is looked at first. One process (the queue's
# training holds the other GPU slot); resumable (system_real.py skips the rows already in its output).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=2
while tmux has-session -t '=pcc-ana-chain0280' 2>/dev/null; do sleep 120; done
date
python - <<'PY'
import json, sys
rows = json.load(open("outputs/runs/ANA-0029/f4_smoke.json"))
ok = len(rows) == 6 and all(r.get("lossless") is True for r in rows)
rf = []
for i in range(3):
    rf += json.load(open(f"outputs/runs/EXP-0260/real_final_s{i}.json"))
ref = {(f"{r['seq']}/{r['frame']}", float(r["posq"])): r for r in rf}
for r in rows:
    if r["kind"] == "lattice":
        x = ref.get((r["key"], float(r["posq"])))
        if x is not None:
            same = 1 + round(x["bpp"] * x["n"] / 8.0) == r["bytes"]
            print(r["key"], r["posq"], "lattice bytes", r["bytes"] - 1, "vs round 2", round(x["bpp"] * x["n"] / 8.0),
                  "SAME" if same else "DIFFERENT")
            ok &= same
print("smoke:", "PASS" if ok else "FAIL", [(r["key"], r["posq"], r["kind"], r.get("lossless")) for r in rows])
sys.exit(0 if ok else 1)
PY
for s in 0 1; do
  python scripts/analysis/system_real.py --run EXP-0260 --octree outputs/runs/EXP-0203/model_final.pt --prev both \
    --shard $s --shards 2 --out outputs/runs/ANA-0029/sysreal_EXP-0260_s${s}of2.json \
    > outputs/runs/ANA-0029/sysreal_EXP-0260_s${s}.log 2>&1
  date
done
