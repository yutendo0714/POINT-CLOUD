"""HB-175 (2026-12-18, ANA-0024 section 4.9): the real codec with and without the chain heads' azimuth offsets on one
frame (a laser crop), same model (no retraining): bytes, losslessness, the offsets' bits and the lateral / range bits.

  python scripts/analysis/head_offset_codec_test.py EXP-0228 08/000400 4,16,64 64 10 [ground]   # run frame posQs max_laser r_ref
"""
import sys, time, json
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts' / 'lattice'))
import pcc.lattice.codec as C
from pcc.lattice.data import LatticeFrames, collate
from pcc.lattice.model import OFF_MM
from train_lattice import load_config, make_model
run, frame, posqs, maxl, rref = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(',')], int(sys.argv[4]), float(sys.argv[5])
ground = len(sys.argv) > 6 and sys.argv[6] == 'ground'          # the step from the laser's ground range
cfg = load_config(str(next((ROOT / 'configs/lattice').glob(f'{run}_*.yaml'))))
model, kw = make_model(cfg['model'])
model.load_state_dict(torch.load(ROOT / 'outputs/runs' / run / 'ckpt_final.pt', map_location='cpu')['model']); model.eval()
seq, fr = frame.split('/')
b = collate([LatticeFrames([str(ROOT / f'data/semantickitti/sequences/{seq}/velodyne/{fr}.bin')])[0]])
keep = b['laser'] < maxl
b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
for q in posqs:
    res = {}
    for name, kq in (('base', kw), ('heads', dict(kw, head_offsets=rref, head_ground=ground))):
        t = time.perf_counter()
        stream, se = C.encode(model, kq, b, q, None, lead=6)
        vox, sd = C.decode(model, kq, stream, None, lead=6)
        vin = np.unique(np.round((b['p'].numpy() * 1000.0 + OFF_MM) / q).astype(np.int64), axis=0)
        ok = np.array_equal(vin, np.unique(vox, axis=0))
        n = se['n']
        res[name] = dict(bpp=8 * se['bytes'] / n, lossless=ok, head_bpp=se['est_bits'].get('head', 0) / n,
                         lat_bpp=se['est_bits'].get('lateral', 0) / n, range_bpp=se['est_bits'].get('range', 0) / n,
                         heads=se.get('heads'), s=round(time.perf_counter() - t, 1))
    d = (res['heads']['bpp'] / res['base']['bpp'] - 1) * 100
    print(f'posQ {q:g}: ' + json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in res.items()}) + f'  heads vs base {d:+.3f}%', flush=True)
