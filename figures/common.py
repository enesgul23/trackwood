"""Style and channel geometry shared by the six figures."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager
import matplotlib.pyplot as plt
import numpy as np

# ---- colors
BLUE, ORANGE, AQUA, VIOLET, GREEN = '#2a78d6', '#eb6834', '#1baf7a', '#6250d6', '#008300'
INK, INK2, MUTED, GRID, GRAY = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#a9a8a3'
PALE, TRANS, TEXT = '#f0efec', '#dedcd5', '#000000'
OUTCOME = {'passed': BLUE, 'trapped': ORANGE, 'unknown': GRAY}
QCOL, QMK = {40: AQUA, 60: INK2}, {40: 'o', 60: 's'}              # discharge (L/s)
MM = 1 / 25.4                                                      # inches per millimeter


def ramp(*cols):
    return matplotlib.colors.LinearSegmentedColormap.from_list('', cols)


VIOLET_SEQ = ramp('#f3f1fd', '#d9d4f7', '#b3a9ee', '#8a7be3', '#6250d6', '#4536a8', '#2b2170')
ORANGE_SEQ = ramp('#fdf1ea', '#f9cdb5', '#f4a17c', '#eb6834', '#c44d1d', '#8a3412')
INK_SEQ = ramp('#dcdbd6', '#a9a8a3', '#7a7975', '#52514e', '#2b2a28', '#0b0b0b')

FONT = 'Liberation Sans' if any(f.name == 'Liberation Sans' for f in matplotlib.font_manager.fontManager.ttflist) else 'Arial'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': [FONT, 'DejaVu Sans'], 'mathtext.fontset': 'custom',
    'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold', 'mathtext.sf': FONT, 'mathtext.cal': FONT,
    'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': TEXT, 'text.color': TEXT, 'xtick.color': INK2, 'ytick.color': INK2,
    'xtick.labelcolor': TEXT, 'ytick.labelcolor': TEXT, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'lines.linewidth': 1.2, 'lines.solid_capstyle': 'round'})


def panel(ax, s, x=-0.02, y=1.02):
    """Panel letter at the upper left of an axes."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='right')


def grid(ax, axis='y'):
    ax.grid(True, axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def wilson(k, n, z=1.96):
    """Share k/n with its Wilson score interval."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, c - h, c + h


def save(fig, script):
    """Write FigN.png (600 dpi) next to FigN_code.py."""
    out = Path(script).resolve().parent / (Path(script).stem.replace('_code', '') + '.png')
    fig.savefig(out, dpi=600, bbox_inches='tight', pad_inches=0.03)
    print(out)


# ---- capture curve, Equation 1: P = 1 / (1 + exp(-(CAP_A + CAP_B y))), fitted to all RF-DETR pieces of known outcome
CAP_A, CAP_B = 12.193293430307829, -25.77926454714526
Y50 = -CAP_A / CAP_B

# ---- image (px) to channel coordinates: X from the OSD tip (m), y = Y/B from the OSD-side wall
B, FPS = 1.2, 119.88                                               # channel width (m), frame rate
XL1, XL2 = 768, 3072                                               # image columns of the lines L1 and L2
TIP, ROOT = np.array([1575., 1220.]), np.array([2467., 692.])      # ends of the OSD
WALL_TOP, WALL_BOTTOM = (-0.013879751461988273, 723.1754385964912), (-0.0013706140350874913, 1742.1578947368416)


def scale(x):
    """Scale at the water surface (m/px)."""
    return B / (1.015 * (np.polyval(WALL_BOTTOM, x) - np.polyval(WALL_TOP, x)))


_columns = np.arange(3841)
_meters = np.concatenate([[0], np.cumsum(scale(_columns[:-1] + 0.5))])


def Xm(x):
    return np.interp(x, _columns, _meters) - np.interp(TIP[0], _columns, _meters)


OSD_X = Xm(np.array([TIP[0], ROOT[0]]))                            # tip and root in channel coordinates
OSD_Y = np.array([(p[1] - np.polyval(WALL_TOP, p[0])) / (np.polyval(WALL_BOTTOM, p[0]) - np.polyval(WALL_TOP, p[0])) for p in (TIP, ROOT)])
