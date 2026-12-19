"""Final confirmation tables (ADR-0018 stage 4, ANA-0022 sections 6 / 6.1), each data set measured once:
  test     = SemanticKITTI 11-21 every 50th scan (413 frames, as the earlier system tables)
  kitti360 = KITTI-360 drives 0003 / 0007 / 0010 every 10th scan (828 frames; never used for a decision)

Per frame and rate (bpp = bits per input point):
  lattice  = the model's estimate (range + lateral, eval_<tag>.json per frame) + the LAT2 step classes and the header
             (steps_graph_firstpass.py per frame; the real coder takes min(LAT2, LAT3)) + the lateral escape excess of
             EXP-0167 (as rate_switch.py) + for inter the relative pose (24 bytes)
  octree   = our AnyPcc + cone 512, real bitstreams (intra 0202, inter 0203 with the previous scan)
  system   = per frame the smaller of the two (+ 1 bit per frame)
  official = AnyPcc (real bitstreams), ELiC (estimate), G-PCC octree IDCM 1 (real; lossless checked)
BD = geometric mean over posQ 4 / 8 / 16 / 32 / 64 of the bpp ratios (identical distortion: lossless at each posQ).

  python scripts/analysis/final_tables.py --out outputs/runs/ANA-0022/final_tables.json
  python scripts/analysis/final_tables.py --round 1219 --out outputs/runs/ANA-0024/final_tables_1219.json   # after HB-170
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402

RATES = [4, 8, 16, 32, 64]
ESC = {4: 0.020, 8: 0.015, 16: 0.010, 32: 0.007, 64: 0.004}       # lateral escape excess, EXP-0167 (dev)

SETS = {
    "test": dict(root="data/semantickitti", seqs=lidar.KITTI_TEST, val_stride=10, frame_stride=50, tag="final",
                 steps="outputs/runs/ANA-steps-graph/lat2_test413.json",
                 octree={"intra": "outputs/runs/EXP-0202r/per_frame.json", "inter": "outputs/runs/EXP-0203r/per_frame.json"},
                 anypcc="outputs/runs/EXP-0170/test413.json", elic="outputs/runs/EXP-0009/per_frame.csv",
                 gpcc="outputs/runs/EXP-0168/oct1_test413.json"),
    "kitti360": dict(root="data/kitti360_seq", seqs=lidar.KITTI360_DRIVES, val_stride=10, frame_stride=10, tag="k360",
                     steps="outputs/runs/ANA-steps-graph/lat2_k360_828.json",
                     octree={"intra": "outputs/runs/EXP-0202k/per_frame.json",
                             "inter": "outputs/runs/EXP-0203k/per_frame.json"},
                     anypcc="outputs/runs/EXP-0170k/k360.json", elic="outputs/runs/EXP-0009k/per_frame.csv",
                     gpcc="outputs/runs/EXP-0226/k360_oct1.json"),
}
CONFIGS = [  # name, lattice run, inter
    ("F1 intra, rate (0192)", "EXP-0192", False),
    ("F2 intra, speed (0228: sectors 8 + 8 bands + geometric surprise)", "EXP-0228", False),
    ("F3' inter, rate (0227: + previous scan, 12 slots)", "EXP-0227", True),
    ("F4 inter, speed (0229)", "EXP-0229", True),
]
# the round after HB-170 (2026-12-18, ANA-0024 4.4): the rows-above windows by decoded azimuths, the inter reference as the
# previous scan's voxel set (prev_dedup), the octree with its side information written (pcc.anypcc.side), and the
# lattice header's side_scales byte counted
CONFIGS_1219 = [
    ("F1'' intra, rate (0241: 0192 + decoded windows)", "EXP-0241", False),
    ("F2'' intra, speed (0239: 0228 + decoded windows)", "EXP-0239", False),
    ("F3''' inter, rate (0242: 0227 + decoded windows + prev_dedup)", "EXP-0242", True),
    ("F4'' inter, speed (0240: 0229 + decoded windows + prev_dedup)", "EXP-0240", True),
]
OCTREE_1219 = {"test": {"intra": "outputs/runs/EXP-0202w/per_frame.json", "inter": "outputs/runs/EXP-0203w/per_frame.json"},
               "kitti360": {"intra": "outputs/runs/EXP-0202wk/per_frame.json",
                            "inter": "outputs/runs/EXP-0203wk/per_frame.json"}}


# the round after HB-181 / HB-192 / HB-194 (2026-12-19): messages on the acquisition graph, the lasers' emitter offsets
# (firing-azimuth steps), the geometric surprise in all four, the compact header; the steps and the header per frame
# from steps_header_frames.py (the real encoder's min(LAT2, LAT3) in firing units + the compact header, payload length
# included), so no separate header byte
CONFIGS_1220 = [
    ("F1''' intra, rate (0257: 0238-line + messages + emitter offsets)", "EXP-0257", False),
    ("F2''' intra, speed (0258: 0239 + messages + emitter offsets)", "EXP-0258", False),
    ("F3'''' inter, rate (0259: 0242 with geometric surprise + messages + emitter offsets)", "EXP-0259", True),
    ("F4''' inter, speed (0260: 0240 + messages + emitter offsets)", "EXP-0260", True),
]
STEPS_1220 = {"test": "outputs/runs/ANA-steps-graph/steps_h0.026_kitti_hdl64_h026_test.json",
              "kitti360": "outputs/runs/ANA-steps-graph/steps_h0.026_kitti_hdl64_h026_kitti360.json"}


def configs_for(rnd: str):
    return {"1217": CONFIGS, "1219": CONFIGS_1219, "1220": CONFIGS_1220}[rnd]


def key(path: str) -> str:
    p = Path(path)
    return f"{p.parts[-3]}/{p.stem}"


def rows_by_key(path: str, field: str = "bpp") -> dict:
    p = ROOT / path
    rows = list(csv.DictReader(open(p))) if p.suffix == ".csv" else json.loads(p.read_text())
    out = {}
    for r in rows:
        if r.get("mode", "oct1") != "oct1":
            continue
        out[(key(r["file"]), float(r["posq"]))] = float(r[field])
    return out


def bd(a: dict, b: dict) -> float:
    return 100.0 * (math.exp(np.mean([math.log(a[q] / b[q]) for q in RATES])) - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/runs/ANA-0022/final_tables.json")
    ap.add_argument("--round", default="1217", choices=["1217", "1219", "1220"],
                    help="1217: the final confirmation of 2026-12-17 (unchanged); 1219: the round after HB-170; "
                         "1220: the round after HB-181 / HB-192 / HB-194")
    ap.add_argument("--real", action="store_true",
                    help="2026-12-19 (ANA-0024 4.8 / 4.10): scale each lattice configuration's composite estimate per rate "
                         "by its measured real / estimate ratio (outputs/runs/<run>/real45_free_gpu.json: the real codec "
                         "with the encoder's choices and the edge-class escape on the 45 test frames; the ratio of the "
                         "means) instead of the escape constant ESC; the ratio carries to the 413 test frames and KITTI-360")
    ap.add_argument("--real-name", default="real45_free_gpu.json", help="the real-bytes file in each run's directory")
    a = ap.parse_args()
    ratios = {}
    if a.real:
        for _, run, _ in configs_for(a.round):
            rp = ROOT / "outputs/runs" / run / a.real_name
            rows = json.loads(rp.read_text())
            ratios[run] = {}
            for q in RATES:
                rr = [r for r in rows if float(r["posq"]) == q]
                assert rr and all(r["lossless"] in (True, None) for r in rr), (run, q)
                est = [r["est_range_bpp"] + r["est_lateral_bpp"] + r["steps_bpp"] + r["header_bpp"] for r in rr]
                ratios[run][q] = float(np.mean([r["bpp"] for r in rr]) / np.mean(est))
            print(f"real / estimate {run} (45 test frames, free choices, edge escape): "
                  + " ".join(f"{100 * (ratios[run][q] - 1):+.2f}%" for q in RATES))
    configs = configs_for(a.round)
    hdr_byte = 8.0 if a.round == "1219" else 0.0                 # the side_scales byte (bits per frame; 1220: included)
    out = {}
    for sname, S in SETS.items():
        if a.round in ("1219", "1220"):
            S = dict(S, octree=OCTREE_1219[sname])
        if a.round == "1220":
            S = dict(S, steps=STEPS_1220[sname])
        val_files = [str(f) for f in lidar.semantickitti_files(ROOT / S["root"], S["seqs"], S["val_stride"])]
        frames = [key(f) for f in val_files if int(Path(f).stem) % S["frame_stride"] == 0]
        steps = {key(r["file"]): (r.get("lat2", r.get("steps")) + r["header_bpp"], r["n"])
                 for r in json.loads((ROOT / S["steps"]).read_text())}
        frames = [f for f in frames if f in steps]
        means = {}
        per = {}
        # official baselines and the octree
        for name, path in [("AnyPcc official", S["anypcc"]), ("ELiC official", S["elic"]), ("G-PCC octree IDCM 1", S["gpcc"]),
                           ("octree intra (AnyPcc + cone 512, 0202)", S["octree"]["intra"]),
                           ("octree inter (+ previous scan, 0203)", S["octree"]["inter"])]:
            d = rows_by_key(path)
            missing = [f for f in frames for q in RATES if (f, float(q)) not in d]
            if missing:
                print(f"{sname}: {name} misses {len(missing)} (frame, rate) pairs, e.g. {missing[:2]}")
            per[name] = {q: {f: d[(f, float(q))] for f in frames if (f, float(q)) in d} for q in RATES}
            means[name] = {q: float(np.mean(list(per[name][q].values()))) for q in RATES}
        # the lattice configurations and the systems
        for cname, run, inter in configs:
            ev = json.loads((ROOT / "outputs/runs" / run / f"eval_{S['tag']}.json").read_text())["val"]
            lat = {}
            for q in RATES:
                pf = ev[str(q)]["per_frame"]
                assert len(pf) == len(val_files), (run, sname, len(pf), len(val_files))
                m = dict(zip([key(f) for f in val_files], pf))
                if a.real:                         # measured real / estimate ratio instead of the escape constant
                    lat[q] = {f: (m[f] + steps[f][0] + (24 * 8.0 / steps[f][1] if inter else 0.0)
                                  + hdr_byte / steps[f][1]) * ratios[run][q] for f in frames}
                else:
                    lat[q] = {f: m[f] + steps[f][0] + ESC[q] + (24 * 8.0 / steps[f][1] if inter else 0.0)
                              + hdr_byte / steps[f][1] for f in frames}
            per[f"lattice {cname}"] = lat
            means[f"lattice {cname}"] = {q: float(np.mean(list(lat[q].values()))) for q in RATES}
            octn = "octree inter (+ previous scan, 0203)" if inter else "octree intra (AnyPcc + cone 512, 0202)"
            sysb, share = {}, {}
            for q in RATES:
                v = [min(lat[q][f], per[octn][q][f]) + 1.0 / steps[f][1] for f in frames]
                sysb[q] = float(np.mean(v))
                share[q] = float(np.mean([lat[q][f] < per[octn][q][f] for f in frames]))
            means[f"system {cname}"] = sysb
            means[f"system {cname} (lattice share)"] = share
        res = {"frames": len(frames), "means": means, "bd": {}}
        refs = ["ELiC official", "AnyPcc official", "G-PCC octree IDCM 1"]
        print(f"\n== {sname}: {len(frames)} frames (bpp per input point; BD = geometric mean of the bpp ratios)")
        print(f"{'method':80s} " + " ".join(f"{q:>7}" for q in RATES) + "   " + "  ".join(f"vs {r.split()[0]:>7}" for r in refs))
        for name, m in means.items():
            if name.endswith("(lattice share)"):
                print(f"{'   lattice chosen':80s} " + " ".join(f"{100 * m[q]:6.0f}%" for q in RATES))
                continue
            bds = {r: bd(m, means[r]) for r in refs}
            res["bd"][name] = bds
            print(f"{name:80s} " + " ".join(f"{m[q]:7.3f}" for q in RATES) + "   " + "  ".join(f"{bds[r]:+9.1f}%" for r in refs))
        out[sname] = res
    # real bitstreams of F1 on the 45 test frames: the composite estimate vs the coder (the 2026-12-17 round)
    rr = []
    if a.round != "1217":
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))
        return
    for part in "abcd":
        f = ROOT / f"outputs/runs/EXP-0192/real45_{part}.json"
        if f.exists():
            rr += json.loads(f.read_text())
    # the 5 frames whose cone codes were clipped before the side_scales fix (2026-12-17), re-coded with the fixed codec
    fix = []
    for f in sorted((ROOT / "outputs/runs/EXP-0192").glob("real45fix_*.json")):
        fix += json.loads(f.read_text())
    fixed = {(r["seq"], r["frame"], float(r["posq"])) for r in fix}
    if fix:
        rr = [r for r in rr if (r["seq"], r["frame"], float(r["posq"])) not in fixed] + fix
        print(f"(F1 real check: {len(fixed)} (frame, rate) pairs re-coded after the side_scales fix)")
    if rr:
        S = SETS["test"]
        val_files = [str(f) for f in lidar.semantickitti_files(ROOT / S["root"], S["seqs"], S["val_stride"])]
        ev = json.loads((ROOT / "outputs/runs/EXP-0192/eval_final.json").read_text())["val"]
        print(f"\n== F1 real bitstreams ({len(rr) // len(RATES)} test frames, all decoded): estimate (model + LAT2 + header + "
              "escape excess) vs the coder's bytes")
        real45 = {}
        for q in RATES:
            rq = [r for r in rr if float(r["posq"]) == q]
            lossless = all(r["lossless"] for r in rq)
            real = np.mean([r["bpp"] for r in rq])
            est = np.mean([r["est_range_bpp"] + r["est_lateral_bpp"] + r["steps_bpp"] + r["header_bpp"] for r in rq])
            print(f"  posQ {q}: frames {len(rq)}, lossless {lossless}, real {real:.4f} bpp, model + coded side {est:.4f} "
                  f"({100 * (real / est - 1):+.2f}%), steps {np.mean([r['steps_bpp'] for r in rq]):.4f}")
            real45[q] = dict(frames=len(rq), lossless=lossless, real=float(real), est=float(est))
        out["f1_real45"] = real45
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
