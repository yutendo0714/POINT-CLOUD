"""Markdown tables from final_tables.py's JSON (2026-12-19): per set (test, KITTI-360), the bpp per rate and the BD
against ELiC official / AnyPcc official / G-PCC, as the results documents show them; the systems' lattice share in a
second table.

  python scripts/analysis/final_tables_md.py outputs/runs/ANA-0024/final_tables_1219.json [--real other.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RATES = ["4", "8", "16", "32", "64"]
REFS = ["ELiC official", "AnyPcc official", "G-PCC octree IDCM 1"]


def table(res: dict, title: str) -> str:
    means, bd = res["means"], res["bd"]
    out = [f"### {title}（{res['frames']} フレーム）", "",
           "| 方式 | posQ 4 | 8 | 16 | 32 | 64 | ELiC 公式比 | AnyPcc 公式比 | G-PCC 比 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for name, m in means.items():
        if name.endswith("(lattice share)"):
            continue
        vals = " | ".join(f"{m[q] if q in m else m[int(q)]:.3f}" for q in RATES)
        b = bd.get(name, {})
        bds = " | ".join(f"{b[r]:+.1f}%" if r in b else "—" for r in REFS)
        bold = name.startswith("system")
        nm = f"**{name}**" if bold else name
        out.append(f"| {nm} | {vals} | {bds} |")
    shares = [(n, m) for n, m in means.items() if n.endswith("(lattice share)")]
    if shares:
        out += ["", "| システムで格子が選ばれた割合 | posQ 4 | 8 | 16 | 32 | 64 |", "|---|---|---|---|---|---|"]
        for n, m in shares:
            out.append(f"| {n.replace(' (lattice share)', '')} | " + " | ".join(
                f"{100 * (m[q] if q in m else m[int(q)]):.0f}%" for q in RATES) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    a = ap.parse_args()
    res = json.loads((ROOT / a.json).read_text())
    names = {"test": "SemanticKITTI 11〜21", "kitti360": "KITTI-360（選択に未使用）"}
    for s, r in res.items():
        print(table(r, names.get(s, s)))
        print()


if __name__ == "__main__":
    main()
