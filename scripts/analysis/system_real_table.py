"""The final system's real bytes on every test frame against the round-1220 table (2026-12-22, ANA-0026 4.1 (c)).

Reads system_real.py's shards (each (frame, rate) written with the coder the table's system chose, plus the frame
byte), checks that all 413 x 5 are there, and reports per rate: the mean real bpp, the mean of the same streams'
estimates (the table's per-frame values for the chosen coder), their ratio, the table's value
(final_tables_1220_hybrid_v2.json, estimates x sample ratios) and the real / table difference; per coder kind the
share and the real / estimate; the decoded sample (lossless) and the times.

  python scripts/analysis/system_real_table.py --run EXP-0258 --shards 2
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TABLE_KEY = {"EXP-0258": "system F2''' intra, speed (0258: 0239 + messages + emitter offsets) + hybrid",
             "EXP-0257": "system F1''' intra, rate (0257: 0238-line + messages + emitter offsets) + hybrid"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0258")
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--partial", action="store_true", help="report whatever rows exist (while the shards run)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for i in range(a.shards):
        f = ROOT / f"outputs/runs/ANA-0026/sysreal_{a.run}_s{i}of{a.shards}.json"
        if f.exists():
            rows += json.loads(f.read_text())
    keys = {(r["key"], float(r["posq"])) for r in rows}
    assert len(keys) == len(rows), "duplicate rows"
    frames = sorted({r["key"] for r in rows})
    if not a.partial:
        assert len(frames) == 413 and len(rows) == 413 * 5, (len(frames), len(rows))
    table = json.loads((ROOT / "outputs/runs/ANA-0024/final_tables_1220_hybrid_v2.json").read_text())["test"]["means"]
    tab = table[TABLE_KEY[a.run]]
    out = {"run": a.run, "frames": len(frames), "rows": len(rows), "rates": {}}
    print(f"{a.run}: {len(frames)} frames, {len(rows)} rows" + (" (partial)" if a.partial else ""))
    for q in (4.0, 8.0, 16.0, 32.0, 64.0):
        rq = [r for r in rows if float(r["posq"]) == q]
        if not rq:
            continue
        real = np.array([r["bpp"] for r in rq])
        est = np.array([r["est_bpp"] for r in rq])
        kinds = {}
        for r in rq:
            kinds.setdefault(r["kind"], []).append(r)
        dec = [r for r in rq if r.get("decoded")]
        tq = tab.get(f"{q:g}")
        rec = dict(real=float(real.mean()), est=float(est.mean()), real_over_est=float(real.mean() / est.mean() - 1),
                   table=tq, real_over_table=(float(real.mean() / tq - 1) if tq else None),
                   kinds={k: dict(share=len(v) / len(rq),
                                  real_over_est=float(np.mean([x["bpp"] for x in v]) / np.mean([x["est_bpp"] for x in v]) - 1))
                          for k, v in kinds.items()},
                   decoded=len(dec), lossless=int(sum(bool(r.get("lossless")) for r in dec)),
                   dec_s_median=float(np.median([r["dec_s"] for r in dec])) if dec else None,
                   enc_s_median=float(np.median([r["enc_s"] for r in rq])))
        out["rates"][f"{q:g}"] = rec
        ks = ", ".join(f"{k} {100 * v['share']:.0f}% ({100 * v['real_over_est']:+.2f}%)" for k, v in rec["kinds"].items())
        print(f"  posQ {q:g}: {len(rq)} frames, real {rec['real']:.4f} bpp, estimate {rec['est']:.4f} "
              f"({100 * rec['real_over_est']:+.2f}%), table {tq:.4f} (real {100 * rec['real_over_table']:+.2f}%); "
              f"decoded {rec['decoded']} lossless {rec['lossless']}; enc {rec['enc_s_median']:.0f} s, "
              f"dec {rec['dec_s_median'] if rec['dec_s_median'] is None else round(rec['dec_s_median'])} s; kinds: {ks}")
    if a.out:
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
