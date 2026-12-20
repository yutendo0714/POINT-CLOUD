"""HB-207 groundwork (2026-12-20, CPU, no model): how much of the hybrid's octree part is already known from the
lattice part's voxels?

The hybrid (HB-200, the file-azimuth sectors of the adopted form) codes the bottom lasers' returns with the octree
independently of the lattice part; the decoder takes the union of the two voxel sets. Per dev frame and rate:
  dup      the octree part's voxels already in the lattice part's set (coded twice today; a conditional octree on the
           union would not code them at all);
  known_l  per octree level l (nodes of 2^l voxels per edge), the share of the octree part's occupied nodes that the
           lattice part's voxels already make occupied (their occupancy bit is implied once the lattice part is decoded:
           a hard constraint on the child-occupancy symbols, before any learned context).
The same 51 frames and splits as hybrid2_codec.py (08 every 20th with a hybrid choice, every 4th).

  python scripts/analysis/hb207_overlap.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402

CHOICE = ROOT / "outputs/runs/ANA-HB199/sec_choice_EXP-0254_s20_lam45_fr300.json"
OUT = ROOT / "outputs/runs/ANA-HB205/hb207_overlap.json"


def keys(v: np.ndarray) -> np.ndarray:
    """One int64 per voxel (coordinates >= 0 and < 2^21: the caller subtracts the frame's minimum)."""
    return (v[:, 0].astype(np.int64) << 42) | (v[:, 1].astype(np.int64) << 21) | v[:, 2].astype(np.int64)


def main():
    from hybrid2_codec import file_keep
    from laser_split_sectors import files_for
    choice = json.loads(CHOICE.read_text())
    files = [f for f in files_for(20, "dev") if f in choice][::4]
    rows = []
    for f in files:
        b = collate([LatticeFrames([f], h_off=0.026)[0]])
        p = b["p"].numpy()
        for q in (32.0, 64.0):
            Ls = choice[f][f"{q:g}_16"]["Ls"]
            keep = file_keep(b, Ls, 16)
            v = np.round((p * 1000.0 + OFF_MM) / q).astype(np.int64)
            v -= v.min(0)
            vl, vo = np.unique(v[keep], axis=0), np.unique(v[~keep], axis=0)
            if not len(vl) or not len(vo):
                continue
            r = dict(frame=Path(f).stem, posq=q, n=len(p), n_lat=int(keep.sum()), vox_lat=len(vl), vox_oct=len(vo),
                     dup=int(np.isin(keys(vo), keys(vl)).sum()), levels=[])
            for lev in range(0, 12):
                no, nl = np.unique(vo >> lev, axis=0), np.unique(vl >> lev, axis=0)
                kn = int(np.isin(keys(no), keys(nl)).sum())
                r["levels"].append(dict(level=lev, nodes_oct=len(no), known=kn))
            rows.append(r)
            print(json.dumps(dict(frame=r["frame"], posq=q, vox_oct=r["vox_oct"], dup=r["dup"],
                                  known=[round(x["known"] / x["nodes_oct"], 3) for x in r["levels"]])), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows))
    for q in (32.0, 64.0):
        rr = [r for r in rows if r["posq"] == q]
        print(f"posQ {q:g}: {len(rr)} frames; octree voxels {np.mean([r['vox_oct'] for r in rr]):.0f}, already in the "
              f"lattice part {100 * np.sum([r['dup'] for r in rr]) / np.sum([r['vox_oct'] for r in rr]):.2f}%")
        for lev in range(12):
            no = np.sum([r["levels"][lev]["nodes_oct"] for r in rr])
            kn = np.sum([r["levels"][lev]["known"] for r in rr])
            print(f"  level {lev:2d} (node {q * 2 ** lev / 1000:7.3f} m): octree nodes {no / len(rr):9.0f} per frame, "
                  f"known from the lattice part {100 * kn / no:5.1f}%")


if __name__ == "__main__":
    main()
