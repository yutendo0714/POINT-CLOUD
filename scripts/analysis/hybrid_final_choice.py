"""The final round's hybrid (ANA-0024 4.22 / 4.23, procedure fixed 2026-12-20 01:05 / 02:20): the per-frame hybrid
configuration for the real-stream measurement of the per-part real / estimate ratios, from a final's exact
recomputation (laser_split_sectors.py exact, n_sec 1 and 16).

Per frame and rate: the 16-sector configuration if it is the cheaper hybrid and has both parts; else the one split L of
HB-199 if 0 < L < 64; else the 16-sector configuration if it has both parts (the best configuration with both parts);
else none (the frame is skipped). Written as hybrid_codec.py --sector-choice input (one L becomes 16 equal sectors).

  python scripts/analysis/hybrid_final_choice.py --run EXP-0257 --files <scans> --out outputs/runs/ANA-HB199/real_choice_EXP-0257.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/runs/ANA-HB199"


def both(Ls) -> bool:
    return any(L < 64 for L in Ls) and any(L > 0 for L in Ls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--tag", default="_lam45_fr300")
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--posq", nargs="+", default=["32", "64"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ex = {r["file"]: r for r in json.loads((OUT / f"sec_exact_{a.run}_{a.dataset}{a.tag}.json").read_text())}
    out, kinds = {}, {}
    for f in a.files:
        f = str(f if Path(f).is_absolute() else ROOT / f)
        r = ex[f]
        out[f] = {}
        for q in a.posq:
            e1, e16 = r[f"{q}_1"], r[f"{q}_16"]
            L1, L16 = e1["Ls"][0], e16["Ls"]
            if e16["bpp"] < e1["bpp"] and both(L16):
                Ls, kind = L16, "16 sectors"
            elif 0 < L1 < 64:
                Ls, kind = [L1] * 16, "one L"
            elif both(L16):
                Ls, kind = L16, "16 sectors (best with both parts)"
            else:
                continue
            out[f][f"{q}_16"] = dict(Ls=Ls)
            kinds[kind] = kinds.get(kind, 0) + 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{a.run}: {sum(len(v) for v in out.values())} (frame, rate) configurations - " +
          ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))


if __name__ == "__main__":
    main()
