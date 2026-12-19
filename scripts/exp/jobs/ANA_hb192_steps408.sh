#!/usr/bin/env bash
# HB-192 (2026-12-19): the real encoder's steps + header on 08 every 10th scan (408), units from the observed azimuths
# and from the firing azimuths (h_off 0.026) - cached for compare_with_steps.py (EXP-0253's decision). CPU.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python - <<'PY'
import sys
sys.path.insert(0, "scripts/analysis")
from compare_with_steps import steps, ROOT
from pcc.data import lidar
files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 10)]
for h in (0.0, 0.026):
    s = steps(files, h)
    import numpy as np
    print(f"h_off {h:g}: steps + header {np.mean([s[f][0] / s[f][1] for f in files]):.4f} bpp over {len(files)} frames")
PY
