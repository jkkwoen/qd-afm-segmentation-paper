#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 3: Q1134 Detailed Segmentation Comparison
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import maximum_position
from skimage.measure import find_contours

plt.style.use(Path(__file__).parent / 'figure_style.mplstyle')

# Font and colors shared by all figures
import paper_style as ps
print('Font:', ps.apply_font())

from qdseg.io import load_height_nm
from qdseg.corrections import AFMCorrections
from qd_methods import segment_rule_based, segment_cellpose

# Paths
RAW_FILE = Path(__file__).parent.parent / 'data' / 'q1134_x15y15_1um.xqd'
OUTPUT_DIR = Path(__file__).parent.parent / 'output'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def plot_zoomed_region(ax, corrected, segmentation_result, x_center, y_center,
                       region_size, x_pixel_nm, y_pixel_nm, title, line_color='white'):
    """Plot a zoomed region with segmentation contours and peaks"""
    half_size = region_size / 2
    x_min_nm, x_max_nm = x_center - half_size, x_center + half_size
    y_min_nm, y_max_nm = y_center - half_size, y_center + half_size

    # Crop one pixel wider than the requested window (floor/ceil) so the image
    # fills the axes; the axes limits below clip it to the exact nm window.
    x_min_px, x_max_px = int(np.floor(x_min_nm / x_pixel_nm)), int(np.ceil(x_max_nm / x_pixel_nm))
    y_min_px, y_max_px = int(np.floor(y_min_nm / y_pixel_nm)), int(np.ceil(y_max_nm / y_pixel_nm))

    img_height, img_width = corrected.shape
    x_min_px, x_max_px = max(0, x_min_px), min(img_width, x_max_px)
    y_min_px, y_max_px = max(0, y_min_px), min(img_height, y_max_px)

    corrected_zoom = corrected[y_min_px:y_max_px, x_min_px:x_max_px]
    segmentation_zoom = segmentation_result[y_min_px:y_max_px, x_min_px:x_max_px]

    # Pixel (row r, col c) covers [c, c+1] * x_pixel_nm by [r, r+1] * y_pixel_nm,
    # so the extent must be the physical edges of the pixels actually cropped.
    extent = [x_min_px * x_pixel_nm, x_max_px * x_pixel_nm,
              y_min_px * y_pixel_nm, y_max_px * y_pixel_nm]
    ax.imshow(corrected_zoom, cmap='gray', origin='lower', extent=extent)

    unique_grains = np.unique(segmentation_zoom)
    unique_grains = unique_grains[unique_grains > 0]

    for grain_id in unique_grains:
        grain_mask_full = (segmentation_result == grain_id)
        mask_uint8 = grain_mask_full.astype(np.uint8)
        contours = find_contours(mask_uint8, 0.5)
        for contour in contours:
            # find_contours uses pixel-centre coordinates; the centre of pixel i
            # lies at (i + 0.5) * pixel size in the image extent.
            contour_nm = (contour + 0.5) * np.array([y_pixel_nm, x_pixel_nm])
            if (np.any((contour_nm[:, 1] >= x_min_nm) & (contour_nm[:, 1] <= x_max_nm) &
                       (contour_nm[:, 0] >= y_min_nm) & (contour_nm[:, 0] <= y_max_nm))):
                ax.plot(contour_nm[:, 1], contour_nm[:, 0], color=line_color, alpha=0.95, linewidth=1.8)

        if np.any(grain_mask_full):
            masked_corrected = np.where(grain_mask_full, corrected, -np.inf)
            peak_pos = maximum_position(masked_corrected)
            peak_pos_nm = ((peak_pos[0] + 0.5) * y_pixel_nm, (peak_pos[1] + 0.5) * x_pixel_nm)
            if (x_min_nm <= peak_pos_nm[1] <= x_max_nm and y_min_nm <= peak_pos_nm[0] <= y_max_nm):
                ax.scatter(peak_pos_nm[1], peak_pos_nm[0], color='red', alpha=0.8, s=30, marker='o')

    ax.set_title(title, fontsize=15)
    ax.set_xlim(x_min_nm, x_max_nm)
    ax.set_ylim(y_min_nm, y_max_nm)
    ax.set_xlabel('x position [nm]', fontsize=15)
    ax.set_ylabel('y position [nm]', fontsize=15)
    ax.tick_params(axis='both', labelsize=12)
    ax.set_aspect('equal')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor('black')
        spine.set_linewidth(1)

def create_details_figure(corrected, classical_result, cellpose_result, x_pixel_nm, y_pixel_nm):
    """Create details figure with 1×4 zoomed regions for both methods"""
    fig = plt.figure(figsize=(16, 8), constrained_layout=True)
    gs_outer = fig.add_gridspec(2, 1, hspace=0.15, wspace=0.25)

    # Top: Rule-Based
    gs_rb_zoom = gs_outer[0, 0].subgridspec(1, 4, hspace=0.1, wspace=0.15)
    regions = [(400, 700), (250, 350), (550, 150), (800, 800)]
    labels_rb = ['(a)', '(b)', '(c)', '(d)']
    for i, (pos, label) in enumerate(zip(regions, labels_rb)):
        ax = fig.add_subplot(gs_rb_zoom[0, i])
        plot_zoomed_region(ax, corrected, classical_result, pos[0], pos[1], 100, x_pixel_nm, y_pixel_nm, '', ps.COLOR_RULE)
        color = 'black' if label == '(a)' else 'black'
        ax.text(-0.08, 1.02, label, transform=ax.transAxes, fontsize=18, va='bottom', ha='right', color=color)

    # Bottom: CellPose
    gs_cp_zoom = gs_outer[1, 0].subgridspec(1, 4, hspace=0.1, wspace=0.15)
    labels_cp = ['(e)', '(f)', '(g)', '(h)']
    for i, (pos, label) in enumerate(zip(regions, labels_cp)):
        ax = fig.add_subplot(gs_cp_zoom[0, i])
        plot_zoomed_region(ax, corrected, cellpose_result, pos[0], pos[1], 100, x_pixel_nm, y_pixel_nm, '', ps.COLOR_CELLPOSE)
        ax.text(-0.08, 1.02, label, transform=ax.transAxes, fontsize=18, va='bottom', ha='right')

    return fig

def main():
    print(f"Generating Figure 3 from {RAW_FILE.name}...")
    height_data_nm, meta = load_height_nm(str(RAW_FILE))
    corrector = AFMCorrections()
    corrected = corrector.correct_1st(height_data_nm)
    corrected = corrector.correct_2nd(corrected)
    corrected = corrector.correct_3rd(corrected)
    corrected = corrector.correct_flat(corrected)
    corrected = corrector.correct_baseline(corrected)

    classical_result = segment_rule_based(corrected, meta=meta)
    cellpose_result = segment_cellpose(corrected, meta=meta)

    pixel_nm = meta.get('pixel_nm', (1.0, 1.0))
    x_pixel_nm = pixel_nm[0] if isinstance(pixel_nm, (list, tuple)) else pixel_nm
    y_pixel_nm = pixel_nm[1] if isinstance(pixel_nm, (list, tuple)) else pixel_nm

    fig = create_details_figure(corrected, classical_result, cellpose_result, x_pixel_nm, y_pixel_nm)
    
    pdf_path = OUTPUT_DIR / 'fig3.pdf'
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    print(f"✅ Saved Figure 3: {pdf_path}")

if __name__ == '__main__':
    main()
