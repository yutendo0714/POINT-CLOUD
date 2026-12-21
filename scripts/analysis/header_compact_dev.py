"""HB-194 (2026-12-19): the compact header's exact size on dev frames (no geometry coding needed: the header is built
from the frame's side information as codec.encode builds it; the payload does not change - tests/test_lattice_header.py).

  python scripts/analysis/header_compact_dev.py --set kitti08 --h-off 0.026      # 08 every 10th (408)
  python scripts/analysis/header_compact_dev.py --set nuscval                    # nuScenes val keyframes every 20th
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice import codec  # noqa: E402


def header_sizes(b: dict, table: str):
    laser = b["laser"].numpy()
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    th0 = np.array([b["th0"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    a = np.array([b["a"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    c = np.array([b["c"].numpy()[ix[0]] if len(ix) else 0.0 for ix in idx])
    m = b["m"].numpy()[0]
    u_list = [b["u"].numpy()[ix].astype(np.int64) for ix in idx]
    unit = float(b["unit"].numpy()[0]) if "unit" in b else None
    ka, kc = codec.side_scales(a, c)
    st = codec.FrameState(16.0, [len(ix) for ix in idx], *codec.quant_side(th0, a, c, ka, kc), m, u_list, unit=unit,
                          side_scale=(ka, kc))
    mg = b"LATN" if unit is not None else b"LAT3"
    raw = codec.header_bytes(st, mg)
    cmp_ = codec.header_bytes(st, mg, table=codec.hdr_table_id(table))
    return len(raw), len(cmp_), len(laser), K, (ka, kc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["kitti08", "nuscval", "nusctest200"], required=True,
                    help="nusctest200 (2026-12-21): the 31 test keyframes of the nuScenes real-byte records (every 200th)")
    ap.add_argument("--h-off", type=float, default=0.026)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from pcc.lattice.data import collate
    rows = []
    if a.set == "kitti08":
        from pcc.data import lidar
        from pcc.lattice.data import LatticeFrames
        files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 10)]
        table = "kitti_hdl64_h026" if a.h_off else "kitti_hdl64_h0"
        ds = LatticeFrames(files, h_off=a.h_off)
    else:
        from pcc.data import nuscenes
        from pcc.lattice.data_nuscenes import NuScenesLatticeFrames
        if a.set == "nuscval":
            files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 20)
        else:
            files = nuscenes.split_files(ROOT / "data/nuscenes_test", "test", True, 200)
        table = "nusc_hdl32"
        ds = NuScenesLatticeFrames(files)
    for i, f in enumerate(files):
        r, c_, n, K, sc = header_sizes(collate([ds[i]]), table)
        rows.append(dict(file=f, raw=r, compact=c_, n=n, K=K, scaled=bool(sc[0] or sc[1])))
    raw = np.array([x["raw"] for x in rows], dtype=float)
    cm = np.array([x["compact"] for x in rows], dtype=float)
    n = np.array([x["n"] for x in rows], dtype=float)
    d_bpp = 8.0 * (raw - cm) / n
    print(f"{a.set} ({table}, {len(rows)} frames): header {raw.mean():.1f} -> {cm.mean():.1f} bytes (+4 payload length); "
          f"{8 * raw.mean() / n.mean():.4f} -> {8 * cm.mean() / n.mean():.4f} bpp; saving per frame mean {d_bpp.mean():.4f} "
          f"bpp (min {d_bpp.min():.4f}, max {d_bpp.max():.4f}); frames with K != table K: "
          f"{sum(x['K'] != codec.hdr_table(codec.hdr_table_id(table))['K'] for x in rows)}, scaled cones: "
          f"{sum(x['scaled'] for x in rows)}")
    out = a.out or f"outputs/runs/ANA-HB194/header_compact_{a.set}{'_h' + str(a.h_off) if a.set == 'kitti08' else ''}.json"
    (ROOT / out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
