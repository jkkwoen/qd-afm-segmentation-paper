#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 2: Q1134 Segmentation Overview
Original height, Rule-Based, and CellPose full views
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import maximum_position
from skimage.measure import find_contours
from mpl_toolkits.axes_grid1 import make_axes_locatable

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

def create_overview_figure(corrected, classical_result, cellpose_result, x_pixel_nm, y_pixel_nm):
    """Create overview figure with corrected, Rule-Based, and CellPose images"""
    from matplotlib.patches import Rectangle
    
    # three image panels of equal size, a shared y axis, and one color bar at the right
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    fig.subplots_adjust(wspace=0.07)

    img_height, img_width = corrected.shape
    extent_x = img_width * x_pixel_nm
    extent_y = img_height * y_pixel_nm
    extent = [0, extent_x, 0, extent_y]

    region_size = 100
    zoom_regions = [
        (400, 700, '(a)'),  # Under-detection
        (250, 350, '(b)'),  # Under-segmentation
        (550, 150, '(c)'),  # Over-segmentation
        (800, 800, '(d)')   # Inaccurate boundary
    ]

    # (a) Corrected AFM image
    ax_corr = axes[0]
    im_corr = ax_corr.imshow(corrected, cmap='gray', origin='lower', extent=extent)
    ax_corr.text(0.0, 1.02, '(a)', transform=ax_corr.transAxes,
                fontsize=18, va='bottom', ha='left', color='black')
    ax_corr.set_xlabel('x position [nm]', fontsize=15)
    ax_corr.set_ylabel('y position [nm]', fontsize=15)
    ax_corr.tick_params(axis='both', labelsize=12)
    ax_corr.set_aspect('equal')

    # (b) Rule-Based overview
    ax_rb = axes[1]
    ax_rb.imshow(corrected, cmap='gray', origin='lower', extent=extent)
    for grain_id in range(1, np.max(classical_result) + 1):
        mask = (classical_result == grain_id).astype(np.uint8)
        contours = find_contours(mask, 0.5)
        for contour in contours:
            contour_nm = (contour + 0.5) * np.array([y_pixel_nm, x_pixel_nm])  # pixel-centre -> extent coordinates
            ax_rb.plot(contour_nm[:, 1], contour_nm[:, 0],
                      color=ps.COLOR_OUTLINE, alpha=0.5, linewidth=0.5, zorder=5)   # outlines above the dots
        grain_mask = (classical_result == grain_id)
        if np.any(grain_mask):
            masked_corrected = np.where(grain_mask, corrected, -np.inf)
            peak_pos = maximum_position(masked_corrected)
            peak_pos_nm = ((peak_pos[0] + 0.5) * y_pixel_nm, (peak_pos[1] + 0.5) * x_pixel_nm)
            ax_rb.scatter(peak_pos_nm[1], peak_pos_nm[0],
                         color=ps.COLOR_PEAK, s=7, marker='o', linewidths=0, zorder=4)   # filled dot

    for x_center, y_center, _ in zoom_regions:
        rect = Rectangle((x_center - region_size/2, y_center - region_size/2),
                        region_size, region_size,
                        linewidth=2, edgecolor='white', facecolor='none', zorder=6)
        ax_rb.add_patch(rect)

    ax_rb.text(0.0, 1.02, '(b)', transform=ax_rb.transAxes,
              fontsize=18, va='bottom', ha='left')
    ax_rb.set_xlabel('x position [nm]', fontsize=15)
    ax_rb.tick_params(axis='both', labelsize=12)
    ax_rb.set_aspect('equal')

    # (c) CellPose overview
    ax_cp = axes[2]
    ax_cp.imshow(corrected, cmap='gray', origin='lower', extent=extent)
    for grain_id in range(1, np.max(cellpose_result) + 1):
        mask = (cellpose_result == grain_id).astype(np.uint8)
        contours = find_contours(mask, 0.5)
        for contour in contours:
            contour_nm = (contour + 0.5) * np.array([y_pixel_nm, x_pixel_nm])  # pixel-centre -> extent coordinates
            ax_cp.plot(contour_nm[:, 1], contour_nm[:, 0],
                      color=ps.COLOR_OUTLINE, alpha=0.5, linewidth=0.5, zorder=5)   # outlines above the dots
        grain_mask = (cellpose_result == grain_id)
        if np.any(grain_mask):
            masked_corrected = np.where(grain_mask, corrected, -np.inf)
            peak_pos = maximum_position(masked_corrected)
            peak_pos_nm = ((peak_pos[0] + 0.5) * y_pixel_nm, (peak_pos[1] + 0.5) * x_pixel_nm)
            ax_cp.scatter(peak_pos_nm[1], peak_pos_nm[0],
                         color=ps.COLOR_PEAK, s=7, marker='o', linewidths=0, zorder=4)   # filled dot

    for x_center, y_center, _ in zoom_regions:
        rect = Rectangle((x_center - region_size/2, y_center - region_size/2),
                        region_size, region_size,
                        linewidth=2, edgecolor='white', facecolor='none', zorder=6)
        ax_cp.add_patch(rect)

    ax_cp.text(0.0, 1.02, '(c)', transform=ax_cp.transAxes,
              fontsize=18, va='bottom', ha='left')
    ax_cp.set_xlabel('x position [nm]', fontsize=15)
    ax_cp.tick_params(axis='both', labelsize=12)
    ax_cp.set_aspect('equal')

    cax = ax_cp.inset_axes([1.03, 0.0, 0.045, 1.0])      # same height as the images
    cbar = fig.colorbar(im_corr, cax=cax)
    cbar.set_label('Height [nm]', fontsize=15)
    cbar.ax.tick_params(labelsize=12)

    return fig

def main():
    print(f"Generating Figure 2 from {RAW_FILE.name}...")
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

    fig = create_overview_figure(corrected, classical_result, cellpose_result, x_pixel_nm, y_pixel_nm)
    
    pdf_path = OUTPUT_DIR / 'fig2.pdf'
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    print(f"✅ Saved Figure 2: {pdf_path}")

if __name__ == '__main__':
    main()
