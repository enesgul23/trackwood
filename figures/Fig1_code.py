"""Figure 1. (a-e) Video frames of run 20060, (f) trajectories in run 20060 and (g) entry positions at L1."""
import matplotlib.patheffects as pe
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from PIL import Image, ImageEnhance

from common import *

DATA = Path(__file__).resolve().parent / 'Fig1_data'

# ---- layout (mm)
H = 132.0                                       # height of the block of panels f and g
LEFT, RIGHT, BOTTOM, TOP = 0.125 * 180, 0.9 * 180, 0.11 * H, 0.88 * H   # axes area of panels f and g
COLGAP = 3.4                                    # gap between the two photo columns
PW = (RIGHT - LEFT - COLGAP) / 2                # width of a full-frame photo panel
CROP = (0, 580, 3840, 1860)                     # x0, y0, x1, y1 (px) of panels a-d (both glass walls in view)
CROP_E = (1380, 580, 2655, 1465)                # x0, y0, x1, y1 (px) of the close-up e, inside CROP
PH = PW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
PHE = PW * (CROP_E[3] - CROP_E[1]) / (CROP_E[2] - CROP_E[0])
ROWGAP = PHE - 2 * PH                           # the close-up spans rows 2 and 3 of the right column
PHOTO_H = 3 * PH + 2 * ROWGAP
Y_PHOTO = TOP + 5.0                            # lower edge of the photo block
FIG_H = Y_PHOTO + PHOTO_H + 1.0
fig = plt.figure(figsize=(180 * MM, FIG_H * MM))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.82], hspace=0.10, left=LEFT / 180, right=RIGHT / 180,
                      bottom=BOTTOM / FIG_H, top=TOP / FIG_H)

# ---- (a-e) video frames of run 20060
PANELS = [('a', 'a.jpg', 576), ('b', 'b.jpg', 864), ('c', 'c.jpg', 1176), ('d', 'd_e.jpg', 2137)]    # file, frame number
F0 = 486                                                             # frame of the first crossing of L1
WHITE = [pe.withStroke(linewidth=1.6, foreground=INK)]               # white text with a dark outline
WLINE = [pe.Stroke(linewidth=2.4, foreground=INK), pe.Normal()]


def wlabel(ax, x, y, s, size=7, **kw):
    return ax.text(x, y, s, color='white', fontsize=size, path_effects=WHITE, **kw)


def photo(file, f, crop, x_mm, y_mm, w_mm, h_mm, s):
    """Frame f, cropped and resized to the axes size, with the time since the first crossing of L1."""
    ax = fig.add_axes([x_mm / 180, y_mm / FIG_H, w_mm / 180, h_mm / FIG_H])
    im = Image.open(DATA / file).convert('RGB').crop(crop)
    im = im.resize((round(w_mm / 25.4 * 600), round(h_mm / 25.4 * 600)), Image.LANCZOS)
    x0, y0, x1, y1 = crop
    ax.imshow(np.asarray(im), extent=(x0, x1, y1, y0), interpolation='none', aspect='auto')
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.axis('off')
    ax.text(-0.008, 1.0, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='top', ha='right')
    wlabel(ax, x0 + 35, y0 + 25, f'$t$ = {(f - F0) / FPS:.2f} s', va='top', ha='left')
    return ax


def scale_bar(ax, length_m, xc, y, text):
    L = length_m / scale(xc)                                         # bar length in image px at column xc
    ax.plot([xc - L / 2, xc + L / 2], [y, y], color='white', lw=1.2, solid_capstyle='butt', path_effects=WLINE)
    wlabel(ax, xc, y - 28, text, size=6.5, ha='center', va='bottom')


X2 = LEFT + PW + COLGAP
rows = [Y_PHOTO + 2 * (PH + ROWGAP), Y_PHOTO + PH + ROWGAP, Y_PHOTO]   # lower edges of rows 1-3
pos = {'a': (LEFT, rows[0]), 'b': (X2, rows[0]), 'c': (LEFT, rows[1]), 'd': (LEFT, rows[2])}
pax = {s: photo(file, f, CROP, *pos[s], PW, PH, s) for s, file, f in PANELS}
ax = pax['a']
ax.axvline(XL1, color='white', lw=0.7, ls=(0, (4, 3)))
wlabel(ax, XL1 + 30, CROP[1] + 25, 'L1', va='top', ha='left')
d_ = (ROOT - TIP) / np.hypot(*(ROOT - TIP))                     # unit vector tip -> root (image px)
ang = np.degrees(np.arctan2(-d_[1], d_[0])); nrm = np.array([-d_[1], d_[0]]) * np.sign(d_[0])
q_ = TIP + 0.55 * (ROOT - TIP) + 55 * nrm
wlabel(ax, q_[0], q_[1], 'OSD', rotation=ang, rotation_mode='anchor', ha='center', va='top')
wlabel(ax, TIP[0] - 45, TIP[1] + 40, 'tip', ha='right', va='top')
wlabel(ax, 1930, 790, 'pocket', ha='center', va='center')
wlabel(ax, 3300, 1800, 'glass side wall', size=6.5, ha='center', va='center')
wlabel(ax, 3030, 830, 'flow', ha='right', va='center')
an = ax.annotate('', xy=(3520, 830), xytext=(3090, 830),
                 arrowprops=dict(arrowstyle='-|>', color='white', lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=7))
an.arrow_patch.set_path_effects(WLINE)
scale_bar(ax, 0.5, 3072, 1640, '0.5 m')
x0, y0, x1, y1 = CROP_E                                               # extent of the close-up, marked in (d)
pax['d'].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='white', lw=0.7, ls=(0, (3, 2))))
wlabel(pax['d'], x1 + 25, y0 + 20, 'e', size=6.5, ha='left', va='top', fontweight='bold')
ax = photo('d_e.jpg', 2137, CROP_E, X2, Y_PHOTO, PW, PHE, 'e')
q_ = TIP + 0.42 * (ROOT - TIP) + 40 * nrm
wlabel(ax, q_[0], q_[1], 'piles', rotation=ang, rotation_mode='anchor', ha='center', va='top')
wlabel(ax, 1945, 905, 'trapped pieces', ha='right', va='center')
wlabel(ax, TIP[0] - 30, TIP[1] + 30, 'tip', ha='right', va='top')
scale_bar(ax, 0.2, 2470, 1405, '0.2 m')

# ---- (f) trajectories on a video frame
ax = fig.add_subplot(gs[0, :])
im = Image.open(DATA / 'f.jpg').convert('RGB')
im = ImageEnhance.Color(im).enhance(0.35); im = ImageEnhance.Brightness(im).enhance(1.12)
ax.imshow(im, extent=(0, 3840, 2160, 0), interpolation='lanczos')
tracks = pd.read_csv(DATA / 'f_tracks.csv')
for outcome, col, lw, al in [('fragment', '#ffffff', 0.35, 0.35), ('passed', BLUE, 0.55, 0.9), ('trapped', ORANGE, 0.55, 0.95)]:
    for _, t in tracks[tracks.outcome == outcome].groupby('track'):
        x, y = t.x_px.values, t.y_px.values
        jump = np.r_[False, np.hypot(np.diff(x), np.diff(y)) > 60]
        x, y = np.insert(x, np.where(jump)[0], np.nan), np.insert(y, np.where(jump)[0], np.nan)
        ax.plot(x, y, color=col, lw=lw, alpha=al)
for xl, lab in [(XL1, 'L1'), (XL2, 'L2')]:
    ax.axvline(xl, color='white', lw=1.0, ls=(0, (5, 3))); ax.text(xl + 25, 540, lab, color='white', fontsize=8, fontweight='bold')
ax.set_xlim(0, 3840); ax.set_ylim(1900, 450); ax.axis('off')
ax.text(60, 540, 'flow', color='white', fontsize=8, va='center')
ax.annotate('', xy=(560, 540), xytext=(300, 540), arrowprops=dict(arrowstyle='-|>', color='white', lw=1.0,
            shrinkA=0, shrinkB=0, mutation_scale=7))
pieces = pd.read_csv(DATA / 'g_pieces.csv')
n = pieces[pieces.run == 20060].outcome.value_counts()
frag = Line2D([], [], color='white', lw=1.0, label='fragment not linked to an L1 entry',
              path_effects=[pe.Stroke(linewidth=2.0, foreground=MUTED), pe.Normal()])
hd = [Line2D([], [], color=BLUE, lw=1.6, label=f'transported past the OSD ({n.passed} pieces)'),
      Line2D([], [], color=ORANGE, lw=1.6, label=f'trapped by the OSD ({n.trapped} pieces)'), frag]
ax.legend(handles=hd, loc='upper right', bbox_to_anchor=(3835, 785), bbox_transform=ax.transData, fontsize=6.3,
          frameon=True, facecolor='white', edgecolor='none', framealpha=0.9, borderaxespad=0,
          title='Run 20060, $N$ = 200, $Q$ = 60 L/s', title_fontsize=6.3, alignment='left')
ax.text(-0.005, 1.0, 'f', transform=ax.transAxes, fontsize=8, fontweight='bold', va='top', ha='right')

# ---- (g) plan view in channel coordinates
ax = fig.add_subplot(gs[1, 0])
X0, X1 = Xm(0), Xm(3840)
ax.add_patch(Rectangle((X0, 0), X1 - X0, B, fc='#f4f8fd', ec='none', zorder=0))
ax.plot([X0, X1], [0, 0], color=INK, lw=1.4); ax.plot([X0, X1], [B, B], color=INK, lw=1.4)
pocket = Polygon([[OSD_X[0], 0], [OSD_X[0], (OSD_Y[0] + 0.06) * B], [OSD_X[1], (OSD_Y[1] + 0.06) * B], [OSD_X[1], 0]], closed=True,
                 fc='#fbe2d6', ec='none', zorder=1)
ax.add_patch(pocket)
xs = np.linspace(OSD_X[0], OSD_X[1], 31)
ax.plot(OSD_X, OSD_Y * B, color=INK, lw=0.8, zorder=3)
ax.scatter(xs, np.interp(xs, OSD_X, OSD_Y) * B, s=7, color=INK, zorder=4, lw=0)
for xl, lab in [(Xm(XL1), 'L1'), (Xm(XL2), 'L2')]:
    ax.plot([xl, xl], [0, B], color=INK, lw=0.8, ls=(0, (4, 2)))
    ax.text(xl, -0.06, f'{lab}\n$X$ = ' + f'{xl:.2f}'.replace('-', '\u2212') + ' m', ha='center', va='bottom', fontsize=6)
ax.annotate('', xy=(1.45, 0.95), xytext=(1.0, 0.95), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.9, shrinkA=0, shrinkB=0))
ax.text(1.22, 0.91, 'flow', fontsize=6, ha='center', va='bottom', color=TEXT)
ax.text(0.30, 0.17, 'pocket', fontsize=6, ha='center', va='center', color=TEXT)
ax.text(1.33, 0.3, 'sheltered zone', fontsize=6, ha='center', color=TEXT)
ax.text(-0.04, 0.64, 'tip', fontsize=6, ha='right', va='top')
ax.text(OSD_X[1] + 0.03, 0.03, 'root', fontsize=6, ha='left', va='top')
ax.text(0.70, 0.43, 'open spur dike (OSD)\n1.20 m, 30\u00b0 to the flow', fontsize=6, rotation=30.7, ha='center', va='center', rotation_mode='anchor', linespacing=1.1)
# coordinate directions
ax.annotate('', xy=(0.45, 1.08), xytext=(0, 1.08), arrowprops=dict(arrowstyle='-|>', lw=0.7, color=INK, shrinkA=0, shrinkB=0))
ax.text(0.47, 1.08, '$X$', fontsize=6.5, va='center')
ax.annotate('', xy=(2.05, 0.40), xytext=(2.05, 0.0), arrowprops=dict(arrowstyle='-|>', lw=0.7, color=INK, shrinkA=0, shrinkB=0))
ax.text(2.09, 0.36, '$Y$', fontsize=6.5)
# channel width
ax.annotate('', xy=(2.3, B), xytext=(2.3, 0), arrowprops=dict(arrowstyle='<|-|>', lw=0.6, color=INK2, shrinkA=0, shrinkB=0))
ax.text(2.26, 0.6, '$B$ = 1.2 m', fontsize=6, rotation=90, ha='right', va='center', color=TEXT)
# entry positions at L1 of all pieces, stacked by outcome, drawn as bars extending upstream from L1
eb = np.arange(0, 1.0001, 0.05); xl1 = float(Xm(XL1)); sc_ = 0.75 / 0.09
left = np.zeros(len(eb) - 1)
for outcome in ['trapped', 'passed', 'unknown']:
    h, _ = np.histogram(pieces[pieces.outcome == outcome].y, eb); h = h / len(pieces)
    for i in range(len(h)):
        if h[i] > 0:
            ax.add_patch(Rectangle((xl1 - (left[i] + h[i]) * sc_, eb[i] * B + 0.004), h[i] * sc_, 0.05 * B - 0.008,
                                   fc=OUTCOME[outcome], ec='none', zorder=2))
    left += h
# key of the bars (colors) and scale bar of the bar length
ax.legend(handles=[Patch(fc=OUTCOME['trapped'], ec='none', label='trapped'), Patch(fc=OUTCOME['passed'], ec='none', label='passed'),
                   Patch(fc=OUTCOME['unknown'], ec='none', label='outcome unknown')],
          loc='upper left', bbox_to_anchor=(xl1 + 0.06, 0.68), bbox_transform=ax.transData, borderaxespad=0, fontsize=6,
          title=f'Entry positions at L1,\nall {len(pieces)} pieces', title_fontsize=6, alignment='left',
          handlelength=1.2, handleheight=0.9, handletextpad=0.5, labelspacing=0.3)
sb = 0.05 * sc_; ysb = B + 0.065
ax.plot([xl1 - sb, xl1], [ysb, ysb], color=INK, lw=0.8, solid_capstyle='butt', clip_on=False)
for xe in (xl1 - sb, xl1):
    ax.plot([xe, xe], [ysb - 0.022, ysb + 0.022], color=INK, lw=0.6, clip_on=False)
ax.text(xl1 + 0.04, ysb, '5% of all pieces', fontsize=6, ha='left', va='center', color=TEXT)
yc_ = Y50 * B
ax.plot([xl1, OSD_X[0]], [yc_, yc_], color=INK, lw=0.8, ls=(0, (1, 1.2)), zorder=3)
ax.text(-0.45, yc_ - 0.02, f'capture-curve center\n$y_{{50}}$ = {Y50:.2f}', fontsize=6, ha='center', va='bottom', color=TEXT)
ax.set_xlim(X0 - 0.05, X1 + 0.05); ax.set_ylim(B + 0.12, -0.12); ax.set_aspect('equal')
ax.set_xlabel('$X$ (m)'); ax.set_ylabel('$Y$ (m)'); ax.set_yticks([0, 0.6, 1.2])
ax.text(-0.02, 1.02, 'g', transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='right')

save(fig, __file__)
