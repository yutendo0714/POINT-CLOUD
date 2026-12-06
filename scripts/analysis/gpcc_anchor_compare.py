"""ANA-0004: how much does the G-PCC anchor move ELiC's BD-rate? (CPU only; reads finished runs)

Part 1 - SparsePCGC's 110 SemanticKITTI test frames (seq 11..21, frames 0, 50, ..., 450), posQ 4..64 (16..12 bit):
  gpcc_v23        EXP-0010: tmc3 bundled with ELiC / RENO (built from mpeg-pcc-tmc13 release-v23.0; identical binary
                  and gpcc.cfg in both repos), its bundled cfg (angular off, IDCM 3, planarModeIdcmUse 32)
  gpcc_v23_opts   ANA-0004-v23-spcgc-opts: the same v23 binary with SparsePCGC's G-PCC options
                  (configs/gpcc/sparsepcgc_opts.cfg)
  gpcc_v23_dup    ANA-0004-v23-keepdup: bundled cfg but duplicate points kept and coded (mergeDuplicatedPoints=0)
  gpcc_v14        SparsePCGC's authors' G-PCC results (TMC13 v14, their options), read from
                  third_party/SparsePCGC/results/comparison_gpcc_sparse.zip (rows in sorted frame order; point counts
                  checked against ours)
  elic_est        official ELiC (D=32) estimated rate with our port (EXP-0009; = upstream within 1e-5)
  elic_real       official ELiC real bitstreams from the upstream compress.py (EXP-0054 run 1)
Part 2 - EXP-0010's 413 frames vs the ELiC paper's own curves (Table 2 anchor "G-PCCv30" = MPEG's Enhanced G-PCC
  test model v30, not public). The paper's per-rate bpp were read from its appendix SVG (RD_KITTI_D1.svg of arXiv
  2511.14070v3) with scripts/analysis/paper_rd_from_svg.py; BD-rates recomputed from those points reproduce
  Table 2 within 0.07 points. Our v23 rates are shown per input point (as ELiC and all our results) and per
  decoded (unique) point (outputs/runs/EXP-0010/unique_points.csv).
All codecs are lossless at each posQ (duplicates merged unless stated), so distortions coincide (as the ELiC paper
states) and BD-rate reduces to rate ratios: mean log-ratio over the five rates, and the standard pchip BD-rate with
PSNR = -20 log10(posQ) (equal 6.02 dB steps; the paper's D1 PSNRs are 87.78 / 82.14 / 76.22 / 70.23 / 64.22).

  python scripts/analysis/gpcc_anchor_compare.py
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.analysis.bdrate import bd_rate, same_distortion_rate_change  # noqa: E402

POSQ = [4, 8, 16, 32, 64]
FRAMES = [(s, f) for s in range(11, 22) for f in range(0, 451, 50)]
SPCGC_ZIP = ROOT / "third_party/SparsePCGC/results/comparison_gpcc_sparse.zip"
SPCGC_CSV = "comparison_gpcc_sparse/gpcc_lossy_kitti_data110.csv"
RUNS = ROOT / "outputs" / "runs"
# ELiC paper (arXiv 2511.14070v3), SemanticKITTI D1, bit depth 16..12, read from RD_KITTI_D1.svg
PAPER_KITTI = {
    "G-PCCv30": [14.3197, 11.3195, 8.4251, 6.1827, 4.6825],
    "ELiC": [10.8706, 8.5131, 6.3374, 4.2348, 2.4591],
    "ELiC-Large": [10.1317, 7.9410, 5.9587, 4.0229, 2.3758],
    "TopNet": [10.5547, 8.1249, 5.8500, 3.8719, 2.2270],
    "Unicorn": [11.0963, 8.6037, 6.3158, 4.1769, 2.4399],
    "RENO-Large": [10.6080, 8.2220, 6.0970, 4.0860, 2.4250],
    "RENO": [12.5030, 9.6860, 7.0910, 4.6530, 2.6680],
}
PAPER_TABLE2_KITTI_D1 = {"ELiC": -29.23, "ELiC-Large": -33.26, "TopNet": -34.10, "Unicorn": -29.28,
                         "RENO-Large": -31.52, "RENO": -20.90}


def key_from_path(p: str) -> tuple[int, int]:
    m = re.search(r"sequences/(\d+)/velodyne/(\d+)\.bin$", p) or re.search(r"(\d+)_(\d+)\.ply$", p)
    return int(m.group(1)), int(m.group(2))


def per_frame(csv: Path, frames=FRAMES, col: str = "bpp") -> pd.DataFrame:
    df = pd.read_csv(csv)
    df["key"] = df["file"].map(key_from_path)
    df = df[df["key"].isin(frames)]
    return df.pivot(index="key", columns="posq", values=col).reindex(frames)[POSQ].rename_axis(None, axis=1)


def spcgc_gpcc(n_points: pd.Series) -> tuple[pd.DataFrame, int]:
    with zipfile.ZipFile(SPCGC_ZIP) as z, z.open(SPCGC_CSV) as f:
        raw = pd.read_csv(f)
    assert len(raw) == len(FRAMES)
    raw.index = FRAMES
    bad = int((raw["num_points_raw"] != n_points.reindex(FRAMES)).sum())
    out = {}
    for r in range(10):
        q = round(1 / float(raw[f"R{r}_posQuantscale"].iloc[0]))
        if q in POSQ:
            out[q] = raw[f"R{r}_bpp"].astype(float)
    return pd.DataFrame(out)[POSQ], bad


def elic_real() -> pd.DataFrame:
    cols = {}
    for q in POSQ:
        df = pd.read_csv(RUNS / f"EXP-0054/KITTI_q1mm/posQ{q}/KITTI_K5_posQ{q}.csv")
        df.index = df["in_file"].map(key_from_path)
        cols[q] = df["bpp"]
    return pd.DataFrame(cols).reindex(FRAMES)[POSQ]


def bd_pair(anchor, test) -> tuple[float, float]:
    psnr = -20 * np.log10(np.asarray(POSQ, float))
    anchor, test = np.asarray(anchor, float), np.asarray(test, float)
    return same_distortion_rate_change(anchor, test), bd_rate(anchor, psnr, test, psnr)


def table(rates: dict[str, np.ndarray], pairs: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for a, t in pairs:
        per = (np.asarray(rates[t]) / np.asarray(rates[a]) - 1) * 100
        mlr, pch = bd_pair(rates[a], rates[t])
        rows.append(dict(anchor=a, test=t, **{f"posQ{q}": v for q, v in zip(POSQ, per)},
                         bd_meanlog=mlr, bd_pchip=pch))
    return pd.DataFrame(rows).round(2)


def main() -> int:
    exp10 = pd.read_csv(RUNS / "EXP-0010/per_frame.csv")
    exp10["key"] = exp10["file"].map(key_from_path)
    n_points = exp10.drop_duplicates("key").set_index("key")["n_points"]

    # ---- part 1: 110 frames
    r110 = {"gpcc_v23": per_frame(RUNS / "EXP-0010/per_frame.csv"),
            "elic_est": per_frame(RUNS / "EXP-0009/per_frame.csv"),
            "elic_real": elic_real()}
    r110["gpcc_v14"], n_bad = spcgc_gpcc(n_points)
    for name, run in (("gpcc_v23_opts", "ANA-0004-v23-spcgc-opts"), ("gpcc_v23_dup", "ANA-0004-v23-keepdup")):
        if (RUNS / run / "per_frame.csv").exists():
            r110[name] = per_frame(RUNS / run / "per_frame.csv")
    for k, v in r110.items():
        assert not v.isna().any().any(), f"{k}: missing frames"
    mean110 = {k: v.mean().values for k, v in r110.items()}
    print(f"== part 1: 110 frames (SparsePCGC CSV rows whose point count differs from ours: {n_bad})")
    print(pd.DataFrame(mean110, index=POSQ).T.round(3).to_string())
    anchors = [k for k in ("gpcc_v23_opts", "gpcc_v14", "gpcc_v23", "gpcc_v23_dup") if k in mean110]
    pairs = [(a, "elic_real") for a in anchors] + [("gpcc_v23", "elic_est"), ("elic_est", "elic_real"),
                                                   ("gpcc_v14", "gpcc_v23_opts"), ("gpcc_v23_opts", "gpcc_v23")]
    if "gpcc_v23_dup" in mean110:
        pairs.append(("gpcc_v23", "gpcc_v23_dup"))
    print(table(mean110, [p for p in pairs if p[0] in mean110 and p[1] in mean110]).to_string(index=False))

    # ---- part 2: 413 frames vs the paper's curves
    files413 = sorted(exp10["key"].unique())
    v23_in = per_frame(RUNS / "EXP-0010/per_frame.csv", files413).mean().values
    uq = RUNS / "EXP-0010/unique_points.csv"
    r413 = {"gpcc_v23": v23_in, "elic_est": per_frame(RUNS / "EXP-0009/per_frame.csv", files413).mean().values}
    if uq.exists():
        u = pd.read_csv(uq)
        u["key"] = u["file"].map(key_from_path)
        e = exp10.merge(u[["key", "posq", "n_unique"]], on=["key", "posq"])
        e["bpp_out"] = e["bytes"] * 8 / e["n_unique"]
        r413["gpcc_v23_per_decoded_pt"] = e.groupby("posq")["bpp_out"].mean()[POSQ].values
        print("\nunique (decoded) / input points, 413 frames:",
              np.round((e["n_unique"] / e["n_points"]).groupby(e["posq"]).mean()[POSQ].values, 4).tolist())
    r413.update({f"paper_{k}": np.asarray(v) for k, v in PAPER_KITTI.items()})
    print(f"\n== part 2: {len(files413)} frames vs the ELiC paper's curves (paper = all test frames)")
    print(pd.DataFrame(r413, index=POSQ).T.round(3).to_string())
    pairs2 = [("gpcc_v23", "paper_G-PCCv30"), ("elic_est", "paper_ELiC"), ("gpcc_v23", "elic_est"),
              ("paper_G-PCCv30", "paper_ELiC")]
    if "gpcc_v23_per_decoded_pt" in r413:
        pairs2.insert(1, ("gpcc_v23_per_decoded_pt", "paper_G-PCCv30"))
    print(table(r413, pairs2).to_string(index=False))
    mixed = np.concatenate([r413["paper_G-PCCv30"][:3], v23_in[3:]])
    print("paper ELiC vs paper G-PCCv30 with its 13/12-bit points replaced by our v23 (pchip):",
          round(bd_pair(mixed, r413["paper_ELiC"])[1], 2))
    print("\nmethods of the paper against other anchors (pchip BD-rate, %; Table 2 = vs G-PCCv30):")
    rows = []
    for m in PAPER_KITTI:
        if m == "G-PCCv30":
            continue
        t = r413[f"paper_{m}"]
        rows.append(dict(method=m, table2=PAPER_TABLE2_KITTI_D1[m], vs_v30_plot=bd_pair(r413["paper_G-PCCv30"], t)[1],
                         vs_our_v23=bd_pair(v23_in, t)[1], vs_ELiC=bd_pair(r413["paper_ELiC"], t)[1]))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
