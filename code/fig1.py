#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 1: Schematic diagram of the semiconductor layer structure
Layers: GaAs, AlGaAs, and InAs Quantum Dots (Surface & Embedded)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages

OUTPUT_DIR = Path(__file__).parent.parent / 'output'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Font and colors shared by all figures
import paper_style as ps
print('Font:', ps.apply_font())

def draw_layer_structure():
    # Colors
    color_gaas = ps.COLOR_GAAS
    color_algaas = ps.COLOR_ALGAAS
    color_inas = ps.COLOR_INAS
    
    # Format: (name, thickness, facecolor, is_qd, is_surface)
    layers_config = [
        ("InAs QD (surface)", 20, color_inas, True, True), 
        ("60-nm GaAs", 25, color_gaas, False, False),
        ("100-nm Al$_{0.4}$Ga$_{0.6}$As", 25, color_algaas, False, False),
        ("40-nm GaAs", 25, color_gaas, False, False),
        ("InAs QD (embedded)", 20, color_inas, True, False),
        ("60-nm GaAs", 25, color_gaas, False, False),
        ("100-nm Al$_{0.4}$Ga$_{0.6}$As", 25, color_algaas, False, False),
        ("GaAs substrate", 25, color_gaas, False, False)
    ]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_aspect('equal')
    
    width = 300 
    total_height = sum(layer[1] for layer in layers_config)
    current_y = total_height

    # Function to draw QDs and Wetting Layer
    def draw_qd_elements(y_level, thickness, qd_color, above_color=None): 
        radius = 12 
        x_positions = np.array([0.15, 0.32, 0.5, 0.68, 0.85]) * width
        wl_height = radius / 3.0
        
        # 1. Wetting Layer
        wl = patches.Rectangle((0, y_level), width, wl_height,
                               linewidth=0, facecolor=qd_color, zorder=10)
        ax.add_patch(wl)
        
        # 2. Seamlessly fill background around QDs up to the layer above
        if above_color:
            bg_height = thickness - wl_height
            bg_rect = patches.Rectangle((0, y_level + wl_height), width, bg_height,
                                       linewidth=0, facecolor=above_color, zorder=5)
            ax.add_patch(bg_rect)
        
        # 3. Draw 5 QDs
        for x in x_positions:
            theta = np.linspace(0, np.pi, 50)
            qx = x + radius * np.cos(theta)
            qy = (y_level + wl_height) + radius * np.sin(theta)
            qx = np.concatenate([[x + radius], qx[::-1], [x - radius]])
            qy = np.concatenate([[y_level + wl_height], qy[::-1], [y_level + wl_height]])
            poly = patches.Polygon(np.column_stack([qx, qy]), closed=True,
                                   facecolor=qd_color, linewidth=0, zorder=11)
            ax.add_patch(poly)

    # Draw layers
    for i, (name, thickness, color, is_qd, is_surface) in enumerate(layers_config):
        if is_qd:
            above_layer_color = None
            if not is_surface and i > 0:
                above_layer_color = layers_config[i-1][2]
                
            draw_qd_elements(current_y - thickness, thickness, color, above_layer_color)
            
            ax.text(width / 2, current_y - thickness / 2, name, 
                    ha='center', va='center', fontsize=13, 
                    color='black', zorder=12)
        else:
            rect = patches.Rectangle((0, current_y - thickness), width, thickness, 
                                     linewidth=0, facecolor=color, zorder=1)
            ax.add_patch(rect)
            ax.text(width / 2, current_y - thickness / 2, name, 
                    ha='center', va='center', fontsize=13, 
                    color='black', zorder=2)
        
        current_y -= thickness

    # Formatting
    ax.set_xlim(-20, width + 20)
    ax.set_ylim(-10, total_height + 10)
    ax.axis('off')
    
    plt.tight_layout()
    return fig

def main():
    print("Generating Figure 1: Final font fix...")
    fig = draw_layer_structure()
    pdf_path = OUTPUT_DIR / 'fig1.pdf'
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, bbox_inches='tight', dpi=300)
        plt.close(fig)
    print(f"✅ Saved Figure 1: {pdf_path}")

if __name__ == '__main__':
    main()
