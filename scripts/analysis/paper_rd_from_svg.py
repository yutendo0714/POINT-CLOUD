"""Read the data points of a matplotlib RD plot published as SVG (e.g. the ELiC paper's appendix figures).

The ELiC arXiv HTML (2511.14070v3) ships its RD curves as SVG: RD_KITTI_D1.svg, RD_Ford_D1.svg, ... under
https://arxiv.org/html/2511.14070v3/. The plotted coordinates are stored exactly, so the per-rate bpp of every
method (incl. the G-PCC v30 anchor, whose numbers are not given in the text) can be recovered:
  * axes: tick marks (black 3.5 pt segments) + tick labels (glyph runs; glyph ids font_<f>_<code> = char codes)
  * series: coloured polylines inside the axes; names from the legend (legend line y -> label on that row)
Download the SVG into a scratch directory and pass its path (the file is data only; it is not kept in the repo).

  python scripts/analysis/paper_rd_from_svg.py <RD_KITTI_D1.svg> [--csv out.csv]
"""
from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET

import numpy as np

SVG = "{http://www.w3.org/2000/svg}"
XL = "{http://www.w3.org/1999/xlink}href"


def nums(s: str) -> list[float]:
    return [float(v) for v in re.findall(r"-?\d*\.?\d+(?:e-?\d+)?", s or "")]


def path_points(d: str) -> np.ndarray:
    """Vertices of an absolute M/L/H/V/Z path (the commands matplotlib's PDF/SVG export uses for lines)."""
    pts, x, y = [], 0.0, 0.0
    for cmd, args in re.findall(r"([MLHVZmlhvzC])([^MLHVZmlhvzC]*)", d or ""):
        v = nums(args)
        if cmd in "ML":
            for i in range(0, len(v) - 1, 2):
                x, y = v[i], v[i + 1]
                pts.append((x, y))
        elif cmd == "H":
            for x in v:
                pts.append((x, y))
        elif cmd == "V":
            for y in v:
                pts.append((x, y))
        elif cmd == "C":
            for i in range(0, len(v) - 5, 6):
                x, y = v[i + 4], v[i + 5]
                pts.append((x, y))
    return np.array(pts) if pts else np.zeros((0, 2))


def parse(path: str) -> dict:
    root = ET.parse(path).getroot()
    H = float(root.get("viewBox").split()[3])
    defs = {id(e) for d in root.iter(SVG + "defs") for e in d.iter()}
    # glyph runs on one baseline -> labels, in path coordinates (y up) like the plot data
    glyphs = []
    for u in root.iter(SVG + "use"):
        m = re.match(r"#font_(\d+)_(\d+)", u.get(XL) or "")
        t = nums(u.get("transform"))
        if id(u) not in defs and m and len(t) == 6:
            glyphs.append((round(H - t[5], 1), t[4], chr(int(m.group(2))), t[0]))
    glyphs.sort(key=lambda g: (-g[0], g[1]))
    labels, cur = [], None
    for y, x, ch, size in glyphs:
        if cur and abs(cur["y"] - y) < 0.5 and x - cur["x1"] < size * 0.9:
            cur["s"] += ch
            cur["x1"] = x
        else:
            cur = dict(y=y, x0=x, x1=x, s=ch)
            labels.append(cur)
    xt, yt, lines = [], [], []
    for p in root.iter(SVG + "path"):
        if id(p) in defs:
            continue
        v = nums(p.get("d"))
        if p.get("stroke") == "#000000" and len(v) == 3:
            d = p.get("d")
            if "V" in d and abs(v[1] - v[2]) < 5:     # x tick: M x y0 V y1 (short)
                xt.append(v[0])
            elif "H" in d and abs(v[0] - v[2]) < 5:   # y tick: M x0 y H x1 (short)
                yt.append(v[1])
        elif p.get("stroke") not in (None, "#000000", "#b0b0b0", "#cccccc") and p.get("fill") in (None, "none"):
            pts = path_points(p.get("d"))
            if len(pts) >= 2:
                lines.append((p.get("stroke"), p.get("stroke-dasharray"), pts))
    return dict(labels=labels, xt=sorted(xt), yt=sorted(yt), lines=lines)


def calibrate(ticks: list[float], labels: list[dict], axis: str) -> tuple[float, float]:
    """value = a * coord + b from the numeric tick labels nearest to each tick."""
    pairs = []
    for t in ticks:
        best = None
        for lab in labels:
            if not re.fullmatch(r"-?\d+(\.\d+)?", lab["s"]):
                continue
            c = (lab["x0"] + lab["x1"]) / 2 if axis == "x" else lab["y"] + 3.8   # baseline below tick centre
            dist = abs(c - t) + (0 if axis == "x" and lab["y"] < 30 or axis == "y" and lab["x0"] < 40 else 1e6)
            if best is None or dist < best[0]:
                best = (dist, float(lab["s"]))
        if best and best[0] < 6:
            pairs.append((t, best[1]))
    c, val = np.array(pairs).T
    a, b = np.polyfit(c, val, 1)
    resid = np.abs(a * c + b - val).max()
    assert resid < 1e-3 * max(1.0, np.abs(val).max()), f"{axis} axis calibration off by {resid}"
    return a, b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("svg")
    ap.add_argument("--csv")
    args = ap.parse_args()
    d = parse(args.svg)
    ax, bx = calibrate(d["xt"], d["labels"], "x")
    ay, by = calibrate(d["yt"], d["labels"], "y")
    # data: polylines across the plot (markers and legend glyphs are a few points wide)
    data = [(c, dash, pts) for c, dash, pts in d["lines"] if len(pts) >= 3 and np.ptp(pts[:, 1]) > 50]
    # legend rows: short horizontal lines (start, marker position, end)
    legend = [(c, dash, pts) for c, dash, pts in d["lines"] if np.ptp(pts[:, 1]) < 1e-6
              and 5 < np.ptp(pts[:, 0]) < 40]
    rows = []
    for c, dash, pts in data:
        leg = [p for cc, dd, p in legend if cc == c and dd == dash]
        name = "?"
        if leg:
            y = leg[0][0, 1]
            cand = sorted((lab for lab in d["labels"] if 0 < lab["x0"] - leg[0][:, 0].max() < 20
                           and abs(lab["y"] + 3.5 - y) < 2), key=lambda lab: lab["x0"])
            name = cand[0]["s"] if cand else "?"
        for x, y in pts:
            rows.append(dict(method=name, colour=c, bpp=ax * x + bx, psnr=ay * y + by))
    import pandas as pd
    df = pd.DataFrame(rows)
    df["point"] = df.groupby("method").cumcount()
    print(df.pivot(index="method", columns="point", values="bpp").round(4).to_string())
    print("PSNR per point:", df.groupby("point")["psnr"].agg(["min", "max"]).round(3).values.tolist())
    if args.csv:
        df.to_csv(args.csv, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
