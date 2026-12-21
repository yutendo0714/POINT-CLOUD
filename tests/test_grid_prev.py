"""grid_prev (2026-12-21, ANA-0026): with the fixed range-image window, "graph" takes the laser's own history from the
graph (its previous returns) and only the rows above from the pixels."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts/lattice"):
    sys.path.insert(0, str(ROOT / p))
SCAN = ROOT / "data/semantickitti/sequences/08/velodyne/000101.bin"


def test_grid_prev_graph_mixes_the_two_windows():
    from hybrid_codec import subset
    from pcc.lattice.context import build_context
    from pcc.lattice.data import collate
    from train_lattice import frames_for, load_config, make_model
    cfg = load_config(str(ROOT / "configs/lattice/EXP-0246_lattice_dev_grid_smoothed.yaml"))
    _, kw = make_model(cfg["model"])
    assert kw.get("grid") and kw.get("grid_src") == "smoothed"
    b = collate([frames_for([str(SCAN)], kw)[0]])
    b = subset(b, (b["laser"] < 16) & (b["u"] < 600))
    P = int(kw.get("prev", 4))
    kw_graph = {k: v for k, v in kw.items() if k not in ("grid", "grid_src")}
    with torch.no_grad():
        c_grid = build_context(b, 16.0, **kw)
        c_mix = build_context(b, 16.0, **dict(kw, grid_prev="graph"))
        c_graph = build_context(b, 16.0, **kw_graph)
    for key in ("ok", "nb"):
        assert torch.equal(c_mix[key][:, :P], c_graph[key][:, :P]), key        # the own history: the graph's
        assert torch.equal(c_mix[key][:, P:], c_grid[key][:, P:]), key         # the rows above: the grid's
    assert not torch.equal(c_grid["ok"][:, :P], c_graph["ok"][:, :P])         # the two histories differ here
