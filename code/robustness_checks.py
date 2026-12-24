#!/usr/bin/env python3
"""Two checks reported in Section 3.5 of the paper, with the synthetic settings of the paper (450 dots,
low dots 4.0 +- 0.75 nm, high dots 8.0 +- 0.6 nm) and the optimized rule-based parameters fixed at
(no smoothing, 3 pixels, 12 nm):
  1. the ranking of the methods for other dot shapes, an explicit tip model, and dots arranged in rows;
  2. a unimodal control: no method produces a spurious second height population.
"""
import sys, itertools, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_benchmark as sb, synthetic_models as sm
from qd_methods import segment_rule_based, segment_cellpose
GEN = dict(n_dots=450, h_small=(4.0, 0.75), h_large=(8.0, 0.6), h_min=2.0)
rule = lambda g: (lambda z: segment_rule_based(z, sb.META, gaussian_sigma=g[0], min_area_px=g[1], min_peak_separation_nm=g[2], use_gpu=False))
M = {'rule-based, default': rule((1.0, 10, 10)), 'rule-based, optimized': rule((0.0, 3, 12)), 'Cellpose, default': lambda z: segment_cellpose(z, meta=sb.META)}
def data(model, seeds, **kw):
    out = []
    for s in seeds:
        img, gt, ap, ids = sm.make(model, seed=s, **{**GEN, **kw}); out.append((sb.preprocess(img, synthetic=True), gt, ap, ids))
    return out
print('=== 1. other generation models (4 test images each; rule-based optimized = fixed 0 / 3 px / 12 nm)')
print(f"{'model':10s} " + ' '.join(f'{m:>34s}' for m in M)); print(f"{'':10s} " + ' '.join(f"{'F1  missed  std/true':>34s}" for _ in M))
for model in sm.MODELS:
    test = data(model, (10, 11, 12, 13)); cells = []
    for m, f in M.items():
        r = sb.mean_metrics([sb.evaluate(f(z), z, gt, ap, ids) for z, gt, ap, ids in test]); cells.append(f"{r['apex_F1']:>18.3f} {r['missed']:6.1f} {r['std_pred'] / r['std_true']:8.2f}")
    print(f'{model:10s} ' + ' '.join(cells), flush=True)
def clean(v):
    v = np.asarray(v, float); return v[np.abs(v - v.mean()) <= 3 * v.std()]
def dbic(v):
    X = clean(v).reshape(-1, 1); return GaussianMixture(1, random_state=0).fit(X).bic(X) - GaussianMixture(2, n_init=5, random_state=0).fit(X).bic(X)
def heights(z, L):
    ids = np.unique(L); ids = ids[ids > 0]; return np.asarray(ndi.maximum(z, L, ids))
print('\n=== 2. unimodal control (8 images per case): images judged to contain two height populations (dBIC > 10)')
print(f"{'true heights':24s} {'source':24s} {'n':>5s} {'median dBIC':>12s} {'two populations':>16s}")
for lab, kw in (('unimodal (6.68 +- 1.99)', dict(h_small=(6.68, 1.99), h_large=(6.68, 1.99))), ('bimodal (4.0 / 8.0)', {})):
    D = data('parabolic', range(20, 28), **kw); rows = {k: [] for k in ['truth'] + list(M)}
    for z, gt, ap, ids in D:
        rows['truth'].append((len(ids), dbic(heights(z, gt))))
        for m, f in M.items():
            h = heights(z, f(z)); rows[m].append((len(h), dbic(h)))
    for k, r in rows.items():
        r = np.array(r); print(f"{lab:24s} {k:24s} {r[:, 0].mean():5.0f} {np.median(r[:, 1]):12.1f} {int((r[:, 1] > 10).sum()):>13d}/{len(r)}", flush=True)
