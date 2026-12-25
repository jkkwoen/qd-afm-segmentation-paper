#!/usr/bin/env python3
"""Example of a synthetic AFM image and its segmentation (Figure 6 of the paper).

Same layout as the overview of the measured image (Figure 2): (a) the image, (b) the result of the
rule-based pipeline and (c) the result of Cellpose, both with default parameters. The image is the first
test image of the evaluation (seed 200; 450 dots, heights 4.0 +- 0.75 nm and 8.0 +- 0.6 nm), after the same
preprocessing as the measured images. The white squares mark the 200 nm x 200 nm part that is enlarged
in the figure of the quantitative evaluation (Figure 7, fig7_table2_benchmark.py).

Usage:  python fig6.py
Output: ../output/fig6.{pdf,png}
"""
import sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_benchmark as sb, synthetic_models as sm
from qd_methods import segment_rule_based, segment_cellpose
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import ndimage
from skimage.measure import find_contours
import paper_style as ps
print('Font:', ps.apply_font())
OUTDIR = HERE.parent / 'output'; OUTDIR.mkdir(exist_ok=True)
OUTNAME = 'fig6'

GEN = dict(n_dots=450, h_small=(4.0, 0.75), h_large=(8.0, 0.6), h_min=2.0)
img, gt, apex, ids = sm.make('parabolic', seed=200, **GEN)
z = sb.preprocess(img, synthetic=True)
n = z.shape[0]; px = sb.PX; size = n * px
results = {'(b)': segment_rule_based(z, sb.META, use_gpu=False), '(c)': segment_cellpose(z, meta=sb.META)}
print(f'synthetic image: {n} x {n} pixels, {size:.0f} nm, {len(ids)} dots, height range {z.min():.2f} to {z.max():.2f} nm')
for k, L in results.items(): print(f'{k}: {len(np.unique(L)) - 1} regions')

# three image panels of equal size, a shared y axis, and one color bar at the right
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
fig.subplots_adjust(wspace=0.07)
extent = [0, size, 0, size]
X0, X1, Y0, Y1 = 600, 800, 200, 400      # part enlarged in the figure of the quantitative evaluation [nm]

def finish(ax, tag, ylabel=False):
    ax.text(0.0, 1.02, tag, transform=ax.transAxes, fontsize=18, va='bottom', ha='left', color='black')
    ax.set_xlabel('x position [nm]', fontsize=15)
    if ylabel: ax.set_ylabel('y position [nm]', fontsize=15)
    ax.tick_params(axis='both', labelsize=12); ax.set_aspect('equal'); ax.set_xlim(0, size); ax.set_ylim(0, size)

ax = axes[0]
im = ax.imshow(z, cmap='gray', origin='lower', extent=extent)
finish(ax, '(a)', ylabel=True)

for ax, (tag, L) in zip(axes[1:], results.items()):
    ax.imshow(z, cmap='gray', origin='lower', extent=extent)
    reg = np.unique(L); reg = reg[reg > 0]
    for g in reg:
        for c in find_contours((L == g).astype(np.uint8), 0.5):      # pixel-centre -> extent coordinates
            ax.plot((c[:, 1] + 0.5) * px, (c[:, 0] + 0.5) * px, color=ps.COLOR_OUTLINE, alpha=0.5, linewidth=0.5, zorder=5)
    peaks = np.array(ndimage.maximum_position(z, labels=L, index=reg))
    ax.scatter((peaks[:, 1] + 0.5) * px, (peaks[:, 0] + 0.5) * px, color=ps.COLOR_PEAK, s=7, marker='o', linewidths=0, zorder=4)   # filled dot
    ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, linewidth=2, edgecolor='white', facecolor='none', clip_on=False, zorder=6))
    finish(ax, tag)

cax = axes[2].inset_axes([1.03, 0.0, 0.045, 1.0])      # same height as the images
cbar = fig.colorbar(im, cax=cax)
cbar.set_label('Height [nm]', fontsize=15); cbar.ax.tick_params(labelsize=12)
fig.savefig(OUTDIR / (OUTNAME + '.pdf'), bbox_inches='tight'); fig.savefig(OUTDIR / (OUTNAME + '.png'), dpi=110, bbox_inches='tight')
print('saved', OUTDIR / (OUTNAME + '.pdf'))
