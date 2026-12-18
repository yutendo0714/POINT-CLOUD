"""2026-12-11: build_context(query=rows) gives the features of those rows as the full computation does (the real codec
computes only the targets of a wavefront step). Floats to 1e-9 (the vectorised kernels may round the last digit
differently on a smaller tensor), integers and flags exactly."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))


def _frame(nuscenes: bool = False):
    from pcc.lattice.data import LatticeFrames, collate
    if nuscenes:
        from pcc.data import nuscenes as ns
        from pcc.lattice.data_nuscenes import NuScenesLatticeFrames
        f = ns.split_files(ROOT / "data/nuscenes", "val", True, 50)[0]
        b = collate([NuScenesLatticeFrames([f])[0]])
    else:
        f = str(sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[400])
        b = collate([LatticeFrames([f])[0]])
    keep = (b["laser"] < 10) & (b["u"] < 700)
    return {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}


def _compare(full: dict, part: dict, q: torch.Tensor, lat_rows: torch.Tensor):
    for key, v in full.items():
        if key == "n":
            continue
        if key == "int":
            for k2, v2 in v.items():
                if not torch.is_tensor(v2):              # metadata (the slots' edge kinds): the same in both
                    assert v2 == part["int"][k2], k2
                    continue
                assert torch.allclose(v2[q], part["int"][k2], rtol=0, atol=1e-9), k2
            continue
        w = part[key]
        if not torch.is_tensor(v):                       # metadata (slot_kind, HB-181): the same in both
            assert v == w, key
            continue
        if key == "lat_f":                    # the previous-firing correction: rows whose r - 1 is queried too
            assert torch.allclose(v[q][lat_rows], w[lat_rows], rtol=0, atol=1e-6), key
            continue
        if v.dtype in (torch.bool, torch.int64, torch.int32):
            assert torch.equal(v[q], w), key
        else:
            fin = torch.isfinite(v[q])
            assert torch.equal(fin, torch.isfinite(w)), key
            assert torch.allclose(v[q][fin].double(), w[fin].double(), rtol=0, atol=1e-6 if v.dtype == torch.float32
                                  else 1e-9), key


@pytest.mark.parametrize("run,nusc", [("EXP-0161", False), ("EXP-0192", False), ("EXP-0195", False),
                                      ("EXP-0143", False), ("EXP-0196", True)])
def test_query_rows_equal_full(run, nusc):
    from pcc.lattice.context import build_context
    from train_lattice import load_config, make_model

    cfgs = list((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))
    if not cfgs:
        pytest.skip("no config")
    _, kw = make_model(load_config(str(cfgs[0]))["model"])
    if kw.get("temporal"):
        pytest.skip("temporal slots need the previous scan")
    b = _frame(nusc)
    N = len(b["p"])
    g = torch.Generator().manual_seed(0)
    q0 = torch.randperm(N, generator=g)[:300].sort().values
    q = torch.unique(torch.cat([q0, (q0 - 1).clamp_min(0)]))            # the targets and their previous rows
    lat_rows = torch.isin(q - 1, q) & (q > 0)
    for posq in (4.0, 64.0):
        with torch.no_grad():
            full = build_context(b, posq, **kw, return_internal=True)
            part = build_context(b, posq, **kw, return_internal=True, query=q)
        _compare(full, part, q, lat_rows)
