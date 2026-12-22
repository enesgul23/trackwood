"""Figure 4. Growth of the accumulation and center of the capture curve."""
import pandas as pd
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import theilslopes

from common import *

DATA = Path(__file__).resolve().parent / 'Fig4_data'

m = pd.read_csv(DATA / 'a_b_rest.csv')
center = pd.read_csv(DATA / 'c_center.csv')
L = np.hypot(np.diff(OSD_X), np.diff(OSD_Y) * B)[0]                # tip-to-root length of the OSD line (m)
Y50_LOW, Y50_HIGH = 0.4659123811331025, 0.48264371797943084        # 95% interval of the center for all pieces (bootstrap)

fig = plt.figure(figsize=(180 * MM, 128 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[0.82, 1.0], hspace=0.42, wspace=0.30)

# ---- (a) the accumulation along the OSD
ax = fig.add_subplot(gs[0, :])
norm = colors.Normalize(0, 80)
sc = ax.scatter(m.along_m, m.upstream_cm, c=m.trapped_before.clip(0, 80), cmap=INK_SEQ, norm=norm, s=7, lw=0.25, edgecolor='white', zorder=3, rasterized=True)
sb = np.arange(0, L + 0.001, 0.15); sc_ = (sb[:-1] + sb[1:]) / 2
for sel, col, lab in [(m.trapped_before < 20, '#a9a8a3', 'median, fewer than 20 pieces already trapped'),
                      (m.trapped_before >= 50, INK, 'median, 50 or more pieces already trapped')]:
    g = m[sel].groupby(pd.cut(m[sel].along_m, sb), observed=False).upstream_cm
    med, nn = g.median().values, g.size().values; ok = nn >= 6
    ax.plot(sc_[ok], med[ok], color=col, lw=1.6, zorder=4, label=lab)
ax.hlines(0, 0, L, color=INK, lw=2.2, zorder=5)                  # the OSD line, from the tip (0) to the root (L)
xs = np.linspace(0, L, 26); ax.scatter(xs, np.zeros_like(xs), s=6, color=INK, zorder=6, lw=0)
ax.text(0.0, -1.0, 'tip', ha='left', va='top', fontsize=6.3)
ax.text(L, -1.0, 'root', ha='right', va='top', fontsize=6.3)
ax.annotate('', xy=(0.20, 17.5), xytext=(0.05, 26.5), arrowprops=dict(arrowstyle='->', lw=0.8, color=INK2, shrinkA=0, shrinkB=0))
ax.text(0.13, 25.0, 'approach flow, 30\u00b0 to the OSD line', fontsize=6, color=TEXT, va='center')
ax.set_xlim(-0.05, L + 0.05); ax.set_ylim(-3.5, 30)
ax.set_aspect(0.01, adjustable='box')   # 1 cm on the vertical axis drawn as 0.01 m, i.e. true scale
ax.set_xlabel('Distance along the OSD from the tip (m)')
ax.set_ylabel('Rest distance upstream of\nthe OSD line (cm)')
ax.legend(loc='upper right', fontsize=6, handlelength=1.6, borderaxespad=0.2)
fig.canvas.draw(); p_ = ax.get_position()
cax = fig.add_axes([p_.x1 + 0.010, p_.y0, 0.009, p_.height])
cb = fig.colorbar(sc, cax=cax, extend='max'); cb.set_label('Pieces already\ntrapped on arrival', fontsize=6.3)
cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
grid(ax, 'y'); panel(ax, 'a', x=-0.075)

# ---- (b) growth per piece already trapped
ax = fig.add_subplot(gs[1, 0])
kb = np.array([-1, 3, 7, 12, 18, 25, 35, 45, 60, 80, 110])
hq = []
for Q in [40, 60]:
    d = m[m.Q == Q]; grp = d.groupby(pd.cut(d.trapped_before, kb), observed=False)
    med, q1, q3, nn, kc = grp.upstream_cm.median(), grp.upstream_cm.quantile(0.25), grp.upstream_cm.quantile(0.75), grp.size(), grp.trapped_before.median()
    ok = nn >= 8
    ax.fill_between(kc[ok], q1[ok], q3[ok], color=QCOL[Q], alpha=0.14, lw=0)
    ax.plot(kc[ok], med[ok], color=QCOL[Q], marker=QMK[Q], ms=3.4, mec='white', mew=0.4, lw=1.2)
    hq.append((Patch(color=QCOL[Q], alpha=0.14, lw=0),
               Line2D([], [], color=QCOL[Q], marker=QMK[Q], ms=3.4, mec='white', mew=0.4, lw=1.2)))
x_ = m.trapped_before.values; y_ = m.upstream_cm.values
b1, b0, b1lo, b1hi = theilslopes(y_[x_ <= 80], x_[x_ <= 80])
xx = np.linspace(0, 80, 10); ax.plot(xx, b0 + b1 * xx, color=INK, lw=0.9, ls=(0, (4, 2)))
ht = Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)))
ax.text(0.03, 0.97, f'{b0:.1f} cm + {b1 * 10:.1f} mm per piece\nalready trapped (95% interval\nof the slope {b1lo * 10:.1f}\u2013{b1hi * 10:.1f} mm)',
        transform=ax.transAxes, fontsize=6, va='top')
ax.set_xlabel('Pieces already trapped on arrival'); ax.set_ylabel('Rest distance upstream of\nthe OSD line (cm)')
ax.set_xlim(0, 90); ax.set_ylim(0, 17)
ax.legend(handles=hq + [ht], labels=['40 L/s, median and IQR', '60 L/s, median and IQR', 'Theil\u2013Sen fit, both discharges,\n80 or fewer pieces already trapped'],
          loc='lower right', fontsize=6, borderaxespad=0.2)
grid(ax, 'y'); panel(ax, 'b', x=-0.13)

# ---- (c) the capture line does not move as the accumulation grows
ax = fig.add_subplot(gs[1, 1])
ax.axhspan(Y50_LOW, Y50_HIGH, color=PALE, lw=0, zorder=0)
ax.axhline(Y50, color=INK2, lw=0.8, ls=(0, (4, 2)), zorder=1)
ax.axhline(0.5, color=MUTED, lw=0.6, zorder=1)                 # lateral position of the OSD tip
for det, mfc, off in [('RF-DETR', None, -1.0), ('YOLO11m', 'white', 1.0)]:
    d = center[center.detector == det]
    few = d.runs < 3
    for sel, alpha in [(~few, 1.0), (few, 0.45)]:
        e = d[sel]
        ax.errorbar(e.trapped_before + off, e.y50, yerr=[(e.y50 - e.y50_low).values, (e.y50_high - e.y50).values], fmt='o', ms=4, color=INK, mfc=mfc or INK,
                    mew=0.9, elinewidth=0.8, capsize=0, alpha=alpha, zorder=3)
ax.set_xlim(0, 88); ax.set_ylim(0.38, 0.56)
ax.set_xlabel('Pieces already trapped on arrival (group median)')
ax.set_ylabel('Center of the capture curve, $y_{50}$')
hd = [Line2D([], [], marker='o', ls='', color=INK, ms=4, label='RF-DETR'),
      Line2D([], [], marker='o', ls='', color=INK, mfc='white', ms=4, label='YOLO11m'),
      Line2D([], [], marker='o', ls='', color=INK, alpha=0.45, ms=4, label='group with two runs only'),
      (Patch(color=PALE, lw=0), Line2D([], [], ls=(0, (4, 2)), lw=0.8, color=INK2)),
      Line2D([], [], lw=0.6, color=MUTED)]
lab = ['RF-DETR', 'YOLO11m', 'group with two runs only', 'all RF-DETR pieces,\n$y_{50}$ and 95% interval', 'OSD tip, $y$ = 0.50']
ax.legend(handles=hd, labels=lab, loc='lower left', fontsize=6, ncol=2, handletextpad=0.4, columnspacing=1.0, handlelength=1.8)
grid(ax, 'y'); panel(ax, 'c', x=-0.13)
save(fig, __file__)
