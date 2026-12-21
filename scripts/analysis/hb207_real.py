"""HB-207 real-coder check (2026-12-21, GPU, EXP-0261-0262's criterion (c)): the hybrid's octree part coded by AnyPcc's
reference coder with the lattice-conditioned model (the lattice part's voxels as the prior's raw cue, identity pose,
decoded at the frame's posQ), decoded and compared; real bytes against the model's estimate.

Frames: the first --frames of the 51 dev frames of hb207_eval.py, posQ 32 / 64, HB-200's per-sector splits. The cone
side information is the frame's cached one on both sides (the hybrid's real streams use the lattice header's values;
the same on both sides either way).

  python scripts/analysis/hb207_real.py --weights outputs/runs/EXP-0262/model_final.pt --frames 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "third_party" / "AnyPcc" / "src"))
from laser_split_sectors import files_for  # noqa: E402

CHOICE = ROOT / "outputs/runs/ANA-HB199/sec_choice_EXP-0254_s20_lam45_fr300.json"
OUT = ROOT / "outputs/runs/ANA-HB207"
OFF_MM = 131072.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cond", type=int, default=1, help="1: the lattice part as the prior's reference; 0: none")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--posq", type=float, nargs="+", default=[32.0, 64.0])
    ap.add_argument("--cone-max-mm", type=float, default=512.0)
    ap.add_argument("--max-prev-mm", type=float, default=4096.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from finetune import hybrid_split, sensor_any
    from hybrid_codec import anypcc_framing, octree_coder
    from pcc.lattice.sensor import read_lattice
    from torchsparse import SparseTensor
    coder, wrap, est = octree_coder(a.weights, a.cone_max_mm, "raw" if a.cond else None, a.max_prev_mm)
    choice = json.loads(CHOICE.read_text())
    files = [f for f in files_for(20, "dev") if f in choice][::4][: a.frames]
    rows = []
    for f in files:
        xyz, laser = read_lattice(f)
        side = sensor_any(f, 0.0, with_prev=False)
        for q in a.posq:
            keep = hybrid_split(xyz, laser, choice[f][f"{q:g}_16"]["Ls"])
            vox = lambda P: np.unique(np.round((P * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)  # noqa: E731
            v_l, v_o = vox(xyz[keep]), vox(xyz[~keep])
            s = dict(m=side["m"], a=side["a"], c=side["c"], rot=0.0, valid=bool(side["valid"]))
            if a.cond and len(v_l):
                s.update(prev=(v_l.astype(np.float64) * q - OFF_MM) / 1000.0, T=np.eye(4), prev_q=q)
            wrap.posq, wrap.sensor = q, s
            stream, _ = coder.compress(v_o.astype(np.float32), return_metadata=True)
            wrap.posq, wrap.sensor = q, dict(s)                  # the decoder's own copy (no cached cue)
            dec, _ = coder.decompress(stream)
            dec = np.unique(np.round(np.asarray(dec)).astype(np.int64), axis=0)
            ok = dec.shape == v_o.shape and bool((dec == v_o).all())
            with torch.no_grad():
                C = torch.from_numpy(np.concatenate([np.zeros((len(v_o), 1), np.int64), v_o], 1).astype(np.int32))
                x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
                e = float(est(x, sensor=dict(s), posq=q, return_bits=True))
            fr = anypcc_framing(stream)
            r = dict(frame=Path(f).stem, posq=q, vox_lat=len(v_l), vox_oct=len(v_o), lossless=ok, bytes=len(stream),
                     framing=fr, est_bits=e, real_over_est=8.0 * (len(stream) - fr) / e - 1.0)
            rows.append(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"hb207_real{a.tag}.json").write_text(json.dumps(rows))
    print(f"all lossless: {all(r['lossless'] for r in rows)}; real / estimate (coded part) "
          f"{100 * np.mean([r['real_over_est'] for r in rows]):+.2f}% (max |.| "
          f"{100 * max(abs(r['real_over_est']) for r in rows):.2f}%)")


if __name__ == "__main__":
    main()
