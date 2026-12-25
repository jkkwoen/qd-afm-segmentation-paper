#!/usr/bin/env python3
"""Optimization of the Cellpose settings on the synthetic images of the paper, reported in Section 3.5
(same protocol as for the rule-based pipeline in fig7_table2_benchmark.py).

Synthetic images: parabolic model, 450 dots, heights 4.0 +- 0.75 nm (33 %) and 8.0 +- 0.6 nm, lower bound 2.0 nm.
Grid search over 24 combinations (diameter, flow threshold, cell probability threshold) on the 10 training
images (seeds 100-109); the best combination is then fixed and evaluated on the 20 test images (seeds 200-219),
together with the default settings.

Usage:  python cellpose_optimization.py     (about 40 minutes with a GPU)
Output: ../output/cellpose_optimization.json; the table is printed.
"""
import sys, json, itertools, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_benchmark as sb, synthetic_models as sm, boundary_small_dots as bd
from qd_methods import segment_cellpose

OUTDIR = HERE.parent / 'output'; OUTDIR.mkdir(exist_ok=True)
GEN = dict(n_dots=450, h_small=(4.0, 0.75), h_large=(8.0, 0.6), h_min=2.0)
TRAIN, TEST = range(100, 110), range(200, 220)
DEFAULT = (None, 0.4, 0.0)
GRID = list(itertools.product([None, 20, 15, 10], [0.4, 0.8], [-1.0, 0.0, 1.0]))


def load(seeds):
    out = []
    for s in seeds:
        img, gt, ap, ids, ex = sm.make('parabolic', seed=s, return_extra=True, **GEN)
        out.append((sb.preprocess(img, synthetic=True), gt, ap, ids, ex))
    return out


def cp(g):
    return lambda z: segment_cellpose(z, meta=sb.META, diameter=g[0], flow_threshold=g[1], cellprob_threshold=g[2])


def full_metrics(f, data):
    per_img, dots = [], []
    for z, gt, ap, ids, ex in data:
        L = f(z); m = sb.evaluate(L, z, gt, ap, ids); m['std_ratio'] = m['std_pred'] / m['std_true']; per_img.append(m)
        dots += bd.per_dot(z, L, gt, ap, ids, ex)
    agg = {k: (float(np.mean([m[k] for m in per_img])), float(np.std([m[k] for m in per_img]))) for k in ('apex_F1', 'n_pred', 'missed', 'merged', 'spurious', 'std_ratio')}
    for lab, sel in (('all', lambda r: True), ('low', lambda r: r['low']), ('high', lambda r: not r['low'])):
        S = [r for r in dots if sel(r)]; F = [r for r in S if r['found']]; e = np.array([r['diam_err'] for r in F])
        agg[f'diam_{lab}'] = dict(n=len(S), found=len(F) / len(S), bias=float(e.mean()), sd=float(e.std()))
    return agg


train, test = load(TRAIN), load(TEST)
print(f'grid search on {len(train)} training images, {len(GRID)} settings (diameter [px], flow threshold, cell probability threshold)', flush=True)
score = {}; t0 = time.time()
for g in GRID:
    score[g] = float(np.mean([sb.evaluate(cp(g)(z), z, gt, ap, ids)['apex_F1'] for z, gt, ap, ids, _ in train]))
    print(f'  diameter {str(g[0]):>4s}  flow {g[1]:.1f}  cellprob {g[2]:+.0f}:  F1 = {score[g]:.4f}   ({time.time() - t0:.0f} s)', flush=True)
best = max(score, key=score.get)
print(f'best: {best} F1 = {score[best]:.4f};  default {DEFAULT}: F1 = {score[DEFAULT]:.4f}')
print('top settings:', [(g, round(v, 4)) for g, v in sorted(score.items(), key=lambda kv: -kv[1])[:6]])

res = {'Cellpose, default': full_metrics(cp(DEFAULT), test), 'Cellpose, optimized': full_metrics(cp(best), test)}
print(f'\nTEST: {len(test)} images; values are mean +- s.d. over images')
print(f"{'':34s}" + ''.join(f'{n:>26s}' for n in res))
rows = [('Detection F1', lambda a: f"{a['apex_F1'][0]:.3f} +- {a['apex_F1'][1]:.3f}"), ('Detected regions per image', lambda a: f"{a['n_pred'][0]:.0f} +- {a['n_pred'][1]:.0f}"),
        ('  missed dots per image', lambda a: f"{a['missed'][0]:.1f} +- {a['missed'][1]:.1f}"), ('  merged dots per image', lambda a: f"{a['merged'][0]:.1f} +- {a['merged'][1]:.1f}"),
        ('  spurious regions per image', lambda a: f"{a['spurious'][0]:.1f} +- {a['spurious'][1]:.1f}"), ('Height std / true std', lambda a: f"{a['std_ratio'][0]:.3f} +- {a['std_ratio'][1]:.3f}"),
        ('Diameter error, all dots [nm]', lambda a: f"{a['diam_all']['bias']:+.2f} +- {a['diam_all']['sd']:.2f}"), ('Diameter error, low dots [nm]', lambda a: f"{a['diam_low']['bias']:+.2f} +- {a['diam_low']['sd']:.2f}"),
        ('Diameter error, high dots [nm]', lambda a: f"{a['diam_high']['bias']:+.2f} +- {a['diam_high']['sd']:.2f}"), ('Low dots found', lambda a: f"{100 * a['diam_low']['found']:.1f} %")]
for lab, f in rows: print(f'{lab:34s}' + ''.join(f'{f(res[n]):>26s}' for n in res))
json.dump(dict(best=list(best), grid={str(k): v for k, v in score.items()}, test=res), open(OUTDIR / 'cellpose_optimization.json', 'w'), indent=1)
print('\nsaved cellpose_optimization.json')
