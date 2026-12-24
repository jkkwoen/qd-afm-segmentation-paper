"""Colors and font shared by all figures of the paper.

Each segmentation approach has the same color in every figure:
  rule-based pipeline, default parameters     light blue
  rule-based pipeline, optimized parameters   dark blue   (same method, other parameters)
  deep learning-based method (Cellpose)       orange
The colors of the layer schematic (Figure 1) are chosen so that they do not coincide with these.
"""
import matplotlib.pyplot as plt
from matplotlib import font_manager

COLOR_RULE = '#6BAED6'        # rule-based pipeline, default parameters
COLOR_RULE_OPT = '#2171B5'    # rule-based pipeline, optimized parameters
COLOR_CELLPOSE = '#F58518'    # Cellpose
COLOR_TRUTH = 'white'         # true regions (synthetic images)
COLOR_PEAK = 'red'            # maximum-height position of a region

LABEL_RULE = 'Rule-based, default'
LABEL_RULE_OPT = 'Rule-based, optimized'
LABEL_CELLPOSE = 'Cellpose, default'

# Layer schematic (Figure 1)
COLOR_GAAS = '#C4C4C4'
COLOR_ALGAAS = '#8F8F8F'
COLOR_INAS = '#3A9E8F'

_FONTS = ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans']


def apply_font():
    """Use Helvetica Neue for text and mathematics (first available font of the list otherwise).
    Call after plt.style.use(), which would otherwise override the font."""
    available = None
    for name in _FONTS:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            available = name
            break
        except ValueError:
            continue
    plt.rcParams.update({
        'font.family': _FONTS,
        'font.weight': 'normal',
        'pdf.fonttype': 42,
        'mathtext.fontset': 'custom',
        'mathtext.rm': available, 'mathtext.it': available + ':italic', 'mathtext.bf': available + ':bold',
    })
    return available
