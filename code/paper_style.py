"""Colors and font shared by all figures of the paper.

All colors are taken from one palette (the color cycle of figure_style.mplstyle).
Each segmentation approach has the same color in every plot:
  rule-based pipeline, default parameters     blue
  rule-based pipeline, optimized parameters   dark blue   (same method, other parameters)
  Cellpose, default settings                  red
  Cellpose, optimized settings                dark red    (same method, other settings)
Region outlines on the AFM images are white for all approaches.
The layer schematic (Figure 1) uses the remaining colors of the palette.
"""
import matplotlib.pyplot as plt
from matplotlib import font_manager

COLOR_RULE = '#3071F6'        # rule-based pipeline, default parameters
COLOR_RULE_OPT = '#2402CE'    # rule-based pipeline, optimized parameters
COLOR_CELLPOSE = '#E96D68'    # Cellpose, default settings
COLOR_CELLPOSE_OPT = '#A8322D' # Cellpose, optimized settings (darker shade of the same red; not in the palette)
COLOR_OUTLINE = 'white'       # region outlines on the AFM images (all approaches)
COLOR_PEAK = 'red'            # maximum-height position of a region

LABEL_RULE = 'Rule-based, default'
LABEL_RULE_OPT = 'Rule-based, optimized'
LABEL_CELLPOSE = 'Cellpose, default'

# Layer schematic (Figure 1)
COLOR_GAAS = '#C1C1C1'
COLOR_ALGAAS = '#999999'
COLOR_INAS = '#9D94C9'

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
