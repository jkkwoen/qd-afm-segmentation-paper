#!/usr/bin/env python3
"""Quantitative evaluation on synthetic images: Figure 6 and Table 2 of the paper.

Synthetic images (parabolic model): 256 x 256 pixels, 1 um x 1 um, 450 dots, heights drawn from two normal
distributions (4.0 +- 0.75 nm for 33 % of the dots, 8.0 +- 0.6 nm for the rest, lower bound 2.0 nm), noise 0.15 nm.
The parameters of the rule-based pipeline are optimized by a grid search (160 combinations) on 10 training
images (seeds 100-109) and then fixed; all methods are evaluated on 20 other images (seeds 200-219).
Cellpose is used with its default settings.
Metrics: detection F1, error counts, height s.d. ratio, half-height diameter error (all / low / high dots).

Usage:  python fig6_table2_benchmark.py        (the defaults are the values used in the paper)
Output: ../output/fig6_table2_benchmark.{pdf,png,json}; the table is printed.
"""
import sys, json, itertools, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_benchmark as sb, synthetic_models as sm, boundary_small_dots as bd
from qd_methods import segment_rule_based, segment_cellpose
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage.measure import find_contours
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10, 'pdf.fonttype': 42})
TRAIN, TEST = range(100, 110), range(200, 220)
import argparse
ap_ = argparse.ArgumentParser(); ap_.add_argument('--n', type=int, default=450); ap_.add_argument('--small', type=float, nargs=2, default=[4.0, 0.75])
ap_.add_argument('--large', type=float, nargs=2, default=[8.0, 0.6]); ap_.add_argument('--hmin', type=float, default=2.0); ap_.add_argument('--tag', default='')
A = ap_.parse_args(); GEN = dict(n_dots=A.n, h_small=tuple(A.small), h_large=tuple(A.large), h_min=A.hmin)
OUTDIR = HERE.parent / 'output'; OUTDIR.mkdir(exist_ok=True)
OUT = 'fig6_table2_benchmark' + (('_' + A.tag) if A.tag else '')
print('generator:', GEN)
def load(seeds):
    out = []
    for s in seeds:
        img, gt, ap, ids, ex = sm.make('parabolic', seed=s, return_extra=True, **GEN); out.append((sb.preprocess(img, synthetic=True), gt, ap, ids, ex))
    return out
rule = lambda g: (lambda z: segment_rule_based(z, sb.META, gaussian_sigma=g[0], min_area_px=g[1], min_peak_separation_nm=g[2], use_gpu=False))
train, test = load(TRAIN), load(TEST)
grid = list(itertools.product([0.0, 0.5, 1.0, 1.5, 2.0], [3, 5, 10, 20], [6, 8, 10, 12, 16, 20, 26, 32]))
score = {g: float(np.mean([sb.evaluate(rule(g)(z), z, gt, ap, ids)['apex_F1'] for z, gt, ap, ids, _ in train])) for g in grid}
best = max(score, key=score.get); top = sorted(score.items(), key=lambda kv: -kv[1])[:6]
print(f'grid search on {len(train)} training images, {len(grid)} settings (smoothing [px], min. area [px], proximity [nm])')
print('  best:', best, f'F1 = {score[best]:.4f};  default (1.0, 10, 10): F1 = {score[(1.0, 10, 10)]:.4f}')
print('  top settings:', [(g, round(v, 4)) for g, v in top])
METHODS = {'Rule-based, default': rule((1.0, 10, 10)), 'Rule-based, optimized': rule(best), 'Cellpose, default': lambda z: segment_cellpose(z, meta=sb.META)}
res = {}; labels_example = {}
for name, f in METHODS.items():
    per_img = []; dots = []
    for k, (z, gt, ap, ids, ex) in enumerate(test):
        L = f(z); m = sb.evaluate(L, z, gt, ap, ids); m['std_ratio'] = m['std_pred'] / m['std_true']; m['mean_diff'] = m['mean_pred'] - m['mean_true']; per_img.append(m)
        dots += bd.per_dot(z, L, gt, ap, ids, ex)
        if k == 0: labels_example[name] = L
    agg = {key: (float(np.mean([m[key] for m in per_img])), float(np.std([m[key] for m in per_img]))) for key in ('apex_F1', 'n_pred', 'missed', 'merged', 'spurious', 'std_ratio', 'mean_diff')}
    for lab, sel in (('all', lambda r: True), ('low', lambda r: r['low']), ('high', lambda r: not r['low'])):
        S = [r for r in dots if sel(r)]; F = [r for r in S if r['found']]; e = np.array([r['diam_err'] for r in F])
        agg[f'diam_{lab}'] = dict(n=len(S), found=len(F) / len(S), true=float(np.mean([r['diam_true'] for r in F])), bias=float(e.mean()), sd=float(e.std()), sem=float(e.std() / np.sqrt(len(e))))
    res[name] = agg
n_true = np.mean([len(t[3]) for t in test])
hh = np.concatenate([t[4]['h'][t[3] - 1] for t in test]); print(f'true heights above substrate: mean {hh.mean():.2f} nm, s.d. {hh.std():.2f} nm; low dots (< 7 nm): {100 * np.mean(hh < 7):.1f} %, mean {hh[hh < 7].mean():.2f} nm; high dots: mean {hh[hh >= 7].mean():.2f} nm; minimum {hh.min():.2f} nm')
print(f'covered by true regions: {100 * np.mean([(t[1] > 0).mean() for t in test]):.0f} %')
print(f'\nTEST: {len(test)} images, {n_true:.0f} true dots per image ({sum(len(t[3]) for t in test)} dots in total); values are mean +- s.d. over images')
print(f"{'':34s}" + ''.join(f'{n:>26s}' for n in METHODS))
rows = [('Detection F1', lambda a: f"{a['apex_F1'][0]:.3f} +- {a['apex_F1'][1]:.3f}"), ('Detected regions per image', lambda a: f"{a['n_pred'][0]:.0f} +- {a['n_pred'][1]:.0f}"),
        ('  missed dots per image', lambda a: f"{a['missed'][0]:.1f} +- {a['missed'][1]:.1f}"), ('  merged dots per image', lambda a: f"{a['merged'][0]:.1f} +- {a['merged'][1]:.1f}"),
        ('  spurious regions per image', lambda a: f"{a['spurious'][0]:.1f} +- {a['spurious'][1]:.1f}"), ('Height std / true std', lambda a: f"{a['std_ratio'][0]:.3f} +- {a['std_ratio'][1]:.3f}"),
        ('Mean height - true mean [nm]', lambda a: f"{a['mean_diff'][0]:+.2f} +- {a['mean_diff'][1]:.2f}"),
        ('Diameter error, all dots [nm]', lambda a: f"{a['diam_all']['bias']:+.2f} +- {a['diam_all']['sd']:.2f}"), ('Diameter error, low dots [nm]', lambda a: f"{a['diam_low']['bias']:+.2f} +- {a['diam_low']['sd']:.2f}"),
        ('Diameter error, high dots [nm]', lambda a: f"{a['diam_high']['bias']:+.2f} +- {a['diam_high']['sd']:.2f}"), ('Low dots found', lambda a: f"{100 * a['diam_low']['found']:.1f} %")]
for lab, f in rows: print(f'{lab:34s}' + ''.join(f'{f(res[n]):>26s}' for n in METHODS))
print('(diameter error: bias +- s.d. over matched dots; low dots: true height < 7 nm above the substrate, n =', res['Cellpose, default']['diam_low']['n'], ')')
json.dump(dict(best=list(best), grid={str(k): v for k, v in score.items()}, test=res, n_test=len(test)), open(OUTDIR / (OUT + '.json'), 'w'), indent=1)

# ------------------------------------------------------------------ figure
cols = {'Rule-based, default': '#4C78A8', 'Rule-based, optimized': '#54A24B', 'Cellpose, default': '#F58518'}
z, gt, ap, ids, ex = test[0]; n = 64; px = sb.PX
fig = plt.figure(figsize=(13.5, 7.4)); gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])
for j, (name, L) in enumerate([('Ground truth', gt)] + list(labels_example.items())):
    ax = fig.add_subplot(gs[0, j]); ax.imshow(z[:n, :n], cmap='gray', origin='lower', extent=[0, n * px, 0, n * px], vmin=0, vmax=13.5)
    for g in np.unique(L[:n, :n]):
        if g == 0: continue
        for c in find_contours((L == g).astype(np.uint8), 0.5): ax.plot((c[:, 1] + 0.5) * px, (c[:, 0] + 0.5) * px, color='white', lw=1.1)
    ax.set_xlim(0, n * px); ax.set_ylim(0, n * px); ax.set_title(name); ax.set_xlabel('x [nm]'); ax.set_ylabel('y [nm]' if j == 0 else '')
    ax.text(-0.02, 1.04, '(%s)' % 'abcd'[j], transform=ax.transAxes, ha='right', va='bottom', fontsize=12)
names = list(METHODS); x = np.arange(3); short = ['Rule-based\ndefault', 'Rule-based\noptimized', 'Cellpose\ndefault']
ax = fig.add_subplot(gs[1, 0]); ax.bar(x, [res[n]['apex_F1'][0] for n in names], yerr=[res[n]['apex_F1'][1] for n in names], color=[cols[n] for n in names], capsize=3)
ax.set_ylim(0.85, 1.0); ax.set_ylabel('Detection F1'); ax.set_xticks(x); ax.set_xticklabels(short, fontsize=9); ax.text(-0.02, 1.04, '(e)', transform=ax.transAxes, ha='right', va='bottom', fontsize=12)
ax = fig.add_subplot(gs[1, 1]); b = np.zeros(3)
for key, hatch, lab in (('missed', '', 'missed'), ('merged', '//', 'merged'), ('spurious', '..', 'spurious')):
    v = np.array([res[n][key][0] for n in names]); ax.bar(x, v, bottom=b, color=[cols[n] for n in names], hatch=hatch, edgecolor='k', lw=0.5, label=lab); b += v
ax.set_ylabel('Errors per image (%d dots)' % A.n); ax.set_xticks(x); ax.set_xticklabels(short, fontsize=9); ax.legend(fontsize=8); ax.text(-0.02, 1.04, '(f)', transform=ax.transAxes, ha='right', va='bottom', fontsize=12)
ax = fig.add_subplot(gs[1, 2]); ax.bar(x, [res[n]['std_ratio'][0] for n in names], yerr=[res[n]['std_ratio'][1] for n in names], color=[cols[n] for n in names], capsize=3); ax.axhline(1, color='k', lw=0.8, ls='--')
ax.set_ylim(0.8, 1.05); ax.set_ylabel('Height s.d. / true s.d.'); ax.set_xticks(x); ax.set_xticklabels(short, fontsize=9); ax.text(-0.02, 1.04, '(g)', transform=ax.transAxes, ha='right', va='bottom', fontsize=12)
ax = fig.add_subplot(gs[1, 3]); w = 0.38
ax.bar(x - w / 2, [res[n]['diam_all']['bias'] for n in names], w, yerr=[res[n]['diam_all']['sd'] for n in names], color=[cols[n] for n in names], capsize=3, label='all dots')
ax.bar(x + w / 2, [res[n]['diam_low']['bias'] for n in names], w, yerr=[res[n]['diam_low']['sd'] for n in names], color=[cols[n] for n in names], capsize=3, hatch='//', edgecolor='k', lw=0.5, label='low dots (< 7 nm)')
ax.axhline(0, color='k', lw=0.8); ax.set_ylabel('Half-height diameter error [nm]'); ax.set_xticks(x); ax.set_xticklabels(short, fontsize=9); ax.legend(fontsize=8, loc='lower right'); ax.text(-0.02, 1.04, '(h)', transform=ax.transAxes, ha='right', va='bottom', fontsize=12)
fig.tight_layout(); fig.savefig(OUTDIR / (OUT + '.png'), dpi=130); fig.savefig(OUTDIR / (OUT + '.pdf'))
print('\nsaved', OUT + '.png / .pdf / .json')
