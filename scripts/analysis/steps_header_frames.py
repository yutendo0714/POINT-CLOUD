"""Per-frame step classes and header as the real encoder writes them (for the final tables of the round after HB-192 /
HB-194, 2026-12-19): the step stream min(LAT2, LAT3) with units from the firing azimuths (h_off) and the compact header
(codec.header_bytes with the sensor table; + 4 bytes of payload length) - data only, no model. Run inside the final
round's job (after the configuration is decided on dev, ADR-0018).

  python scripts/analysis/steps_header_frames.py --set test --h-off 0.026 --table kitti_hdl64_h026
  python scripts/analysis/steps_header_frames.py --set kitti360 --h-off 0.026 --table kitti_hdl64_h026
  python scripts/analysis/steps_header_frames.py --set dev --h-off 0.026 --table kitti_hdl64_h026      # 08 every 10th
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402

SETS = {"test": ("data/semantickitti", lidar.KITTI_TEST, 10, 50),
        "kitti360": ("data/kitti360_seq", lidar.KITTI360_DRIVES, 10, 10),
        "dev": ("data/semantickitti", ["08"], 10, 10)}


def frame_row(b: dict, table: str | None) -> dict:
    from spindle_protocol import step_bits
    sb, _, kind = step_bits(b)
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    th0 = np.array([b["th0"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    a = np.array([b["a"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    c = np.array([b["c"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    u_list = [b["u"].numpy()[ix].astype(np.int64) for ix in idx]
    ka, kc = codec.side_scales(a, c)
    st = codec.FrameState(16.0, [len(ix) for ix in idx], *codec.quant_side(th0, a, c, ka, kc), b["m"].numpy()[0], u_list,
                          side_scale=(ka, kc))
    hb = len(codec.header_bytes(st, b"LAT3", table=codec.hdr_table_id(table))) + 4
    n = int(len(laser))
    return dict(n=n, steps=float(sb) / n, kind=kind, header_bpp=8.0 * hb / n, K=K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), required=True)
    ap.add_argument("--h-off", type=float, default=0.026)
    ap.add_argument("--table", default="kitti_hdl64_h026")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root, seqs, vs, fs = SETS[a.set]
    files = [str(f) for f in lidar.semantickitti_files(ROOT / root, seqs, vs) if int(Path(f).stem) % fs == 0]
    ds = LatticeFrames(files, h_off=a.h_off)
    rows = []
    for i, f in enumerate(files):
        r = frame_row(collate([ds[i]]), a.table)
        r["file"] = f
        rows.append(r)
        if i % 50 == 0:
            print(f"  {a.set}: {i} / {len(files)}", flush=True)
    out = a.out or f"outputs/runs/ANA-steps-graph/steps_h{a.h_off:g}_{a.table or 'raw'}_{a.set}.json"
    (ROOT / out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / out).write_text(json.dumps(rows))
    print(f"{a.set}: {len(rows)} frames -> {out}")


if __name__ == "__main__":
    main()
