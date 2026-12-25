#!/usr/bin/env python3
"""Quantitative evaluation on synthetic images: Figure 7 and Table 2 of the paper.

Synthetic images (parabolic model): 256 x 256 pixels, 1 um x 1 um, 450 dots, heights drawn from two normal
distributions (4.0 +- 0.75 nm for 33 % of the dots, 8.0 +- 0.6 nm for the rest, lower bound 2.0 nm), noise 0.15 nm.
The parameters of the rule-based pipeline are optimized by a grid search (160 combinations) on 10 training
images (seeds 100-109) and then fixed; all methods are evaluated on 20 other images (seeds 200-219).
Cellpose is evaluated with its default settings and with the settings selected by cellpose_optimization.py.
Metrics: detection F1, error counts, height s.d. ratio, half-height diameter error (all / low / high dots).

Usage:  python fig7_table2_benchmark.py        (the defaults are the values used in the paper)
Output: ../output/fig7_table2_benchmark.{pdf,png,json}; the table is printed.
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
from scipy import ndimage
import paper_style as ps
ps.apply_font(); plt.rcParams.update({'font.size': 10})
TRAIN, TEST = range(100, 110), range(200, 220)
import argparse
ap_ = argparse.ArgumentParser(); ap_.add_argument('--n', type=int, default=450); ap_.add_argument('--small', type=float, nargs=2, default=[4.0, 0.75])
ap_.add_argument('--large', type=float, nargs=2, default=[8.0, 0.6]); ap_.add_argument('--hmin', type=float, default=2.0); ap_.add_argument('--tag', default='')
A = ap_.parse_args(); GEN = dict(n_dots=A.n, h_small=tuple(A.small), h_large=tuple(A.large), h_min=A.hmin)
OUTDIR = HERE.parent / 'output'; OUTDIR.mkdir(exist_ok=True)
OUT = 'fig7_table2_benchmark' + (('_' + A.tag) if A.tag else '')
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
# Cellpose settings selected by cellpose_optimization.py on the same training images (diameter [px], flow threshold, cell probability threshold)
CP_OPT = (10, 0.8, -1.0)
METHODS = {'Rule-based, default': rule((1.0, 10, 10)), 'Rule-based, optimized': rule(best), 'Cellpose, default': lambda z: segment_cellpose(z, meta=sb.META),
           'Cellpose, optimized': lambda z: segment_cellpose(z, meta=sb.META, diameter=CP_OPT[0], flow_threshold=CP_OPT[1], cellprob_threshold=CP_OPT[2])}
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
plt.rcParams.update({'font.size': 12})
names = list(METHODS); nm_ = len(names); x = np.arange(nm_)
col = [ps.COLOR_RULE, ps.COLOR_RULE_OPT, ps.COLOR_CELLPOSE, ps.COLOR_CELLPOSE_OPT]
z, gt, ap, ids, ex = test[0]; px = sb.PX; N_ = z.shape[0]
X0, X1, Y0, Y1 = 600, 800, 200, 400      # enlarged part of the first test image [nm]
r0, r1, c0, c1 = int(Y0 / px) - 1, int(Y1 / px) + 2, int(X0 / px) - 1, int(X1 / px) + 2
fig = plt.figure(figsize=(13.5, 7.9), layout='constrained')
sub_top, sub_bot, sub_leg = fig.subfigures(3, 1, height_ratios=[1.0, 1.25, 0.11])
letters = iter('abcdefghi')
def tag(ax, dx=-0.02): ax.text(dx, 1.04, '(%s)' % next(letters), transform=ax.transAxes, ha='right', va='bottom', fontsize=13)
axes = sub_top.subplots(1, 5)
for j, (ax, (name, L)) in enumerate(zip(axes, [('Ground truth', gt)] + list(labels_example.items()))):
    ax.imshow(z, cmap='gray', origin='lower', extent=[0, N_ * px, 0, N_ * px], vmin=0, vmax=13.5)
    for g in np.unique(L[r0:r1, c0:c1]):
        if g == 0: continue
        for c in find_contours((L == g).astype(np.uint8), 0.5): ax.plot((c[:, 1] + 0.5) * px, (c[:, 0] + 0.5) * px, color=ps.COLOR_OUTLINE, lw=1.0)
    # maximum-height position of each region (for the ground truth: the true apex of each dot)
    reg = np.unique(L); reg = reg[reg > 0]; pk = np.array(ap) if j == 0 else np.array(ndimage.maximum_position(z, labels=L, index=reg))
    ax.scatter((pk[:, 1] + 0.5) * px, (pk[:, 0] + 0.5) * px, color=ps.COLOR_PEAK, s=9, marker='o', zorder=4)
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_title(name, fontsize=12); ax.set_xlabel('x [nm]'); ax.set_xticks([X0, (X0 + X1) // 2, X1]); ax.set_yticks([Y0, (Y0 + Y1) // 2, Y1])
    if j == 0: ax.set_ylabel('y [nm]')
    else: ax.set_yticklabels([])
    tag(ax)

def method_axis(ax):
    """x axis with one position per approach: default / optimized, grouped by method."""
    ax.set_xticks(x); ax.set_xticklabels(['default', 'optimized'] * 2, fontsize=9.5); ax.set_xlim(-0.6, nm_ - 0.4)
    sec = ax.secondary_xaxis('bottom'); sec.set_xticks([0.5, 2.5]); sec.set_xticklabels(['Rule-based', 'Cellpose'], fontsize=11)
    sec.tick_params(length=0, pad=19); sec.spines['bottom'].set_visible(False); ax.axvline(1.5, color='0.8', lw=0.8)

def broken_axis(ax, ticks, top):
    """y axis that does not start at zero: the bottom of the axis is labeled 0 and a break mark is drawn above it."""
    lo = ticks[0]; y0 = lo - 0.13 * (top - lo); ax.set_ylim(y0, top)
    ax.set_yticks([y0] + list(ticks)); ax.set_yticklabels(['0'] + [f'{v:.2f}' for v in ticks])
    f = 0.5 * (lo - y0) / (top - y0); d = 0.012; kw = dict(transform=ax.transAxes, clip_on=False)
    ax.plot([0, 0], [f - d, f + d], color='w', lw=3, zorder=10, solid_capstyle='butt', **kw)
    for yy in (f - d, f + d): ax.plot([-0.025, 0.025], [yy - 0.012, yy + 0.012], color='k', lw=0.9, zorder=11, **kw)

def points(ax, key, ylabel, ticks, top):
    """One point per approach (mean over the test images) with the s.d. over the images as error bar."""
    for i, nm in enumerate(names):
        m, s = res[nm][key]
        ax.errorbar(i, m, yerr=s, fmt='o', ms=9, color=col[i], ecolor='k', elinewidth=1.2, capsize=4, zorder=3)
        below = m + s > 0.96      # keep the label clear of the reference line at 1.0
        ax.annotate(f'{m:.3f}', (i, m - s if below else m + s), xytext=(0, -5 if below else 5), textcoords='offset points', ha='center', va='top' if below else 'bottom', fontsize=10.5)
    ax.axhline(1.0, color='k', lw=0.8, ls='--'); ax.set_ylabel(ylabel); ax.grid(axis='y', alpha=0.3); method_axis(ax); broken_axis(ax, ticks, top)

axb = sub_bot.subplots(1, 4, gridspec_kw=dict(width_ratios=[1, 1.2, 1, 1.05]))
ax = axb[0]; points(ax, 'apex_F1', 'Detection F1 score', [0.80, 0.85, 0.90, 0.95, 1.00], 1.02); tag(ax, -0.12)
ax = axb[1]; w = 0.2; kinds = ['missed', 'merged', 'spurious']; handles = []
for i, nm in enumerate(names):
    v = [res[nm][k][0] for k in kinds]; e = [res[nm][k][1] for k in kinds]; xs = np.arange(3) + (i - (nm_ - 1) / 2) * w
    handles.append(ax.bar(xs, v, w, yerr=e, color=col[i], edgecolor='k', lw=0.5, capsize=2))
    for xx, vv, ee in zip(xs, v, e): ax.text(xx, vv + ee + 1.5, f'{vv:.0f}' if vv >= 10 else f'{vv:.1f}', ha='center', va='bottom', fontsize=8)
ax.set_xticks(np.arange(3)); ax.set_xticklabels(['Missed\ndots', 'Merged\ndots', 'Spurious\nregions'], fontsize=10.5); ax.set_ylabel('Errors per image (%d dots)' % A.n)
ax.set_ylim(0, 75); ax.grid(axis='y', alpha=0.3); ax.set_axisbelow(True); tag(ax, -0.12)
ax = axb[2]; points(ax, 'std_ratio', 'Height s.d. / true s.d.', [0.60, 0.70, 0.80, 0.90, 1.00], 1.06); tag(ax, -0.12)
ax = axb[3]; groups = [('diam_all', 'All dots'), ('diam_low', 'Low dots\n(< 7 nm)'), ('diam_high', 'High dots')]
for i, nm in enumerate(names):
    for j, (k, _) in enumerate(groups):
        ax.errorbar(j + (i - (nm_ - 1) / 2) * 0.18, res[nm][k]['bias'], yerr=res[nm][k]['sd'], fmt='o', ms=7, color=col[i], ecolor='k', elinewidth=1.1, capsize=3, zorder=3)
ax.axhline(0, color='k', lw=0.8, ls='--'); ax.set_xticks(range(3)); ax.set_xticklabels([g[1] for g in groups], fontsize=10.5); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel('Half-height diameter error [nm]'); ax.grid(axis='y', alpha=0.3); tag(ax, -0.12)
sub_leg.legend(handles, names, loc='center', ncol=nm_, frameon=False, fontsize=12)
fig.savefig(OUTDIR / (OUT + '.png'), dpi=130); fig.savefig(OUTDIR / (OUT + '.pdf'))
print('\nsaved', OUT + '.png / .pdf / .json')
