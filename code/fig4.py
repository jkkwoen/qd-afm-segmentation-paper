#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 4: Q1134 Height Distribution Comparison
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import ndimage
from scipy.stats import gaussian_kde
from matplotlib.backends.backend_pdf import PdfPages

plt.style.use(Path(__file__).parent / 'figure_style.mplstyle')

# Font and colors shared by all figures
import paper_style as ps
print('Font:', ps.apply_font())

from qdseg.io import load_height_nm
from qdseg.corrections import AFMCorrections
from qd_methods import segment_rule_based, segment_cellpose

# Same AFM image as fig2.py / fig3.py
RAW_FILE = Path(__file__).parent.parent / 'data' / 'q1134_x15y15_1um.xqd'
OUTPUT_DIR = Path(__file__).parent.parent / 'output'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def remove_outliers(values: np.ndarray, n_std: float = 3.0) -> np.ndarray:
    if len(values) == 0: return values
    mean, std = np.mean(values), np.std(values)
    return values[(values >= mean - n_std * std) & (values <= mean + n_std * std)]

def get_q1134_height_data():
    """Segment the Q1134 image with both methods (same preprocessing and default
    parameters as fig2.py / fig3.py) and return the maximum height of each region."""
    height_data_nm, meta = load_height_nm(str(RAW_FILE))
    corrector = AFMCorrections()
    corrected = corrector.correct_1st(height_data_nm)
    corrected = corrector.correct_2nd(corrected)
    corrected = corrector.correct_3rd(corrected)
    corrected = corrector.correct_flat(corrected)
    corrected = corrector.correct_baseline(corrected)

    labels = {
        'Classical': segment_rule_based(corrected, meta=meta),
        'CellPose': segment_cellpose(corrected, meta=meta),
    }
    all_heights = {}
    for method, lab in labels.items():
        ids = np.unique(lab)
        ids = ids[ids > 0]
        heights = ndimage.maximum(corrected, labels=lab, index=ids)
        print(f"{method}: {len(ids)} regions, height s.d. {np.std(heights):.3f} nm")
        all_heights[method] = remove_outliers(np.asarray(heights, dtype=float), n_std=3.0)
        print(f"  after 3-sigma outlier removal: {len(all_heights[method])} regions, "
              f"height s.d. {np.std(all_heights[method]):.3f} nm")
    return all_heights

def create_height_distribution_plot(height_data):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    methods = {
        'Classical': {'label': ps.LABEL_RULE, 'color': ps.COLOR_RULE},
        'CellPose': {'label': ps.LABEL_CELLPOSE, 'color': ps.COLOR_CELLPOSE},
    }
    for idx, (method_key, method_info) in enumerate(methods.items()):
        ax = axes[idx]
        heights = height_data[method_key]
        if len(heights) == 0: continue
        ax2 = ax.twinx()
        ax2.set_zorder(ax.get_zorder() - 1)
        ax.patch.set_visible(False)
        if len(heights) > 1:
            kde = gaussian_kde(heights)
            x_range = np.linspace(heights.min(), heights.max(), 300)
            ax2.plot(x_range, kde(x_range), color='#000000', linewidth=2.5, alpha=0.9, zorder=1)
            ax2.fill_between(x_range, kde(x_range), alpha=0.15, color='#000000', zorder=1)
            ax2.set_ylabel('Kernel Density Estimate', fontsize=17, color='#000000')
            ax2.tick_params(axis='y', labelcolor='#000000', labelsize=17)
            ax2.set_ylim(bottom=0)
        bins = np.arange(heights.min(), heights.max() + 0.2, 0.2)
        ax.hist(heights, bins=bins, alpha=1.0, color=method_info['color'], edgecolor='black', linewidth=0.5, zorder=2)
        ax.set_xlabel('Height [nm]', fontsize=17)
        ax.set_ylabel('Count', fontsize=17)
        ax.tick_params(axis='both', labelsize=17)
        ax.set_xlim(5, 15)
        ax.set_ylim(0, 40)
        if len(heights) > 1: ax2.set_ylim(0.0, 0.3)
        ax.grid(axis='y', alpha=0.3)
        label = '(a)' if idx == 0 else '(b)'
        lbl_color = 'black' if label == '(a)' else 'black'
        ax.text(-0.08, 1.02, label, transform=ax.transAxes, fontsize=18, va='bottom', ha='right', color=lbl_color)
    plt.tight_layout()
    return fig

def main():
    height_data = get_q1134_height_data()
    if height_data is None: return
    fig = create_height_distribution_plot(height_data)
    pdf_path = OUTPUT_DIR / 'fig4.pdf'
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    print(f"✅ Saved Figure 4: {pdf_path}")

if __name__ == '__main__':
    main()
