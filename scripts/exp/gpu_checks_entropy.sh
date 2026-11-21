#!/usr/bin/env bash
# Re-run of the HB-10 GPU test (2026-11-21), in one lent slot (scripts/exp/run_with_slot.sh). The first run checked
# BoE[0], which is not necessarily one of the experts used at bit depth >= 11; the test now checks the experts that
# ran and that entropy degrees are spread (degree_std) while uniform ones are not. Also the GFA identity tests,
# since gfa3d.py now records degree_std in last_stats (statistics only).
set -uo pipefail
fails=0
python -m pytest -q tests/test_gfa3d.py -k "entropy_degree or identity_at_init or global_quota_and_gpool" -p no:cacheprovider \
  || fails=$((fails + 1))
echo "[gpu-checks-entropy] failures: $fails"
[ "$fails" -eq 0 ]
