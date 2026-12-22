"""Figure 5. Velocity and orientation of the passing pieces (RF-DETR)."""
import pandas as pd
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import *

DATA = Path(__file__).resolve().parent / 'Fig5_data'

cells = pd.read_csv(DATA / 'a_velocity.csv')
profiles = pd.read_csv(DATA / 'b_profiles.csv')
angles = pd.read_csv(DATA / 'c_angles.csv')
xe, ye = np.arange(-1.8, 2.5001, 0.1), np.linspace(0, B, 21)       # edges of the velocity cells (m)
xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
Um = np.full((len(yc), len(xc)), np.nan); Vm = Um.copy()
row, col = np.digitize(cells.Y_m, ye) - 1, np.digitize(cells.X_m, xe) - 1
Um[row, col], Vm[row, col] = cells.U_U0, cells.V_U0
XL1m, XL2m = float(Xm(XL1)), float(Xm(XL2))

fig = plt.figure(figsize=(180 * MM, 132 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[0.9, 1.0], width_ratios=[1.55, 1.0], hspace=0.30, wspace=0.28)

# ---- (a) one normalized velocity map for both discharges
ax = fig.add_subplot(gs[0, :])
norm = colors.Normalize(0.4, 1.5)
pc = ax.pcolormesh(xe, ye, Um, cmap=VIOLET_SEQ, norm=norm, shading='flat', rasterized=True, zorder=1)
P0, P1 = np.array([OSD_X[0], OSD_Y[0] * B]), np.array([OSD_X[1], OSD_Y[1] * B])
XX, YY = np.meshgrid(xc, yc)
_t = np.clip(((XX - P0[0]) * (P1 - P0)[0] + (YY - P0[1]) * (P1 - P0)[1]) / np.sum((P1 - P0) ** 2), 0, 1)
msk = np.isnan(Um) | (np.hypot(XX - (P0[0] + _t * (P1 - P0)[0]), YY - (P0[1] + _t * (P1 - P0)[1])) < 0.045)
ax.streamplot(xc, yc, np.where(msk, np.nan, Um), np.where(msk, np.nan, Vm), color=INK2, linewidth=0.4, density=(2.4, 0.9),
              arrowsize=0.45, zorder=3, broken_streamlines=True)
ax.plot(OSD_X, OSD_Y * B, color=INK, lw=1.8, solid_capstyle='butt', zorder=6)
for xl, lab in [(XL1m, 'L1'), (XL2m, 'L2')]:
    ax.axvline(xl, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=5)
    ax.text(xl + 0.03, -0.03, lab, ha='left', va='bottom', fontsize=6.5, zorder=8)
ax.set_xlim(xe[0], xe[-1]); ax.set_ylim(B, 0); ax.set_aspect('equal')
ax.set_xlabel('Streamwise distance from the OSD tip, $X$ (m)'); ax.set_ylabel('$Y$ (m)')
for s_ in ['top', 'right']: ax.spines[s_].set_visible(True)
fig.canvas.draw(); p_ = ax.get_position()
cax = fig.add_axes([p_.x1 + 0.010, p_.y0, 0.009, p_.height])
cb = fig.colorbar(pc, cax=cax, extend='both'); cb.set_label('Median streamwise\nwood velocity, $U$/$U_0$', fontsize=6.5)
cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
panel(ax, 'a', x=-0.045)

# ---- (b) speed and angle along the path of the passing pieces
sub = gs[1, 0].subgridspec(2, 1, hspace=0.10)
axu = fig.add_subplot(sub[0]); axt = fig.add_subplot(sub[1], sharex=axu)
for ax_ in (axu, axt):
    ax_.axvspan(OSD_X[0], OSD_X[1], color=PALE, lw=0, zorder=0)
    for xl in (XL1m, XL2m):
        ax_.axvline(xl, color=INK, lw=0.6, ls=(0, (4, 2)), zorder=1)
hq = []
for Q in [40, 60]:
    d = profiles[(profiles.quantity == 'U_U0') & (profiles.Q == Q)]
    axu.fill_between(d.X_m, d.q1, d.q3, color=QCOL[Q], alpha=0.14, lw=0)
    axu.plot(d.X_m, d['median'], color=QCOL[Q], lw=1.3, marker=QMK[Q], ms=2.6, mec='white', mew=0.3)
    hq.append((Patch(color=QCOL[Q], alpha=0.14, lw=0), Line2D([], [], color=QCOL[Q], lw=1.3, marker=QMK[Q], ms=2.6, mec='white', mew=0.3)))
axu.axhline(1, color=MUTED, lw=0.6)
axu.set_ylabel('$U$/$U_0$'); axu.set_ylim(0.85, 1.55)
axu.text(0.5, 1.50, 'OSD', ha='center', fontsize=6, color=TEXT, va='top')
for xl, lab in [(XL1m, 'L1'), (XL2m, 'L2')]:     # line labels above the frame, centered on the lines
    axu.text(xl, 1.56, lab, fontsize=6.3, va='bottom', ha='center', clip_on=False)
axu.legend(handles=hq, labels=['40 L/s', '60 L/s'], loc='upper left', bbox_to_anchor=(XL1m + 0.05, 1.54),
           bbox_transform=axu.transData, fontsize=6,
           title='passing pieces,\nmedian and IQR', title_fontsize=6, alignment='left', borderaxespad=0.1, borderpad=0.1,
           handlelength=1.6)
plt.setp(axu.get_xticklabels(), visible=False)
grid(axu, 'y'); panel(axu, 'b', x=-0.10)
d = profiles[profiles.quantity == 'theta_deg']
axt.fill_between(d.X_m, d.q1, d.q3, color=BLUE, alpha=0.14, lw=0)
axt.plot(d.X_m, d['median'], color=BLUE, lw=1.3, marker='o', ms=2.6, mec='white', mew=0.3)
axt.axhline(45, color=MUTED, lw=0.6, ls=(0, (3, 2)))
axt.text(-0.88, 46.5, 'median |$\\theta$| for a\nrandom orientation', fontsize=6, color=TEXT, va='bottom', ha='left', linespacing=1.1)
axt.set_ylabel('|$\\theta$| (\u00b0)'); axt.set_ylim(0, 75); axt.set_yticks([0, 15, 30, 45, 60, 75])
axt.set_xlim(-1.8, 2.5); axt.set_xlabel('Streamwise distance from the OSD tip, $X$ (m)')
grid(axt, 'y')
fig.align_ylabels([axu, axt])

# ---- (c) each passing piece at L1 and at L2
ax = fig.add_subplot(gs[1, 1])
bb = np.arange(0, 90.01, 15); bc = (bb[:-1] + bb[1:]) / 2
grp = angles.groupby(pd.cut(angles.theta_L1_deg, bb), observed=False).theta_L2_deg
med, q1, q3 = grp.median(), grp.quantile(0.25), grp.quantile(0.75)
ax.scatter(angles.theta_L1_deg, angles.theta_L2_deg, s=4, color=BLUE, alpha=0.30, lw=0, rasterized=True, clip_on=False)
ax.fill_between(bc, q1, q3, color=INK, alpha=0.10, lw=0)
ax.plot(bc, med, color=INK, lw=1.4, marker='o', ms=3.2, mec='white', mew=0.4)
ax.plot([0, 90], [0, 90], color=MUTED, lw=0.8, ls=(0, (3, 2)))
ax.set_xlim(0, 90); ax.set_ylim(0, 90); ax.set_aspect('equal'); ax.set_xticks([0, 15, 30, 45, 60, 75, 90]); ax.set_yticks([0, 15, 30, 45, 60, 75, 90])
ax.set_xlabel('|$\\theta$| at L1 (\u00b0)'); ax.set_ylabel('|$\\theta$| at L2 (\u00b0)')
hc = [(Patch(color=INK, alpha=0.10, lw=0), Line2D([], [], color=INK, lw=1.4, marker='o', ms=3.2, mec='white', mew=0.4)),
      Line2D([], [], color=MUTED, lw=0.8, ls=(0, (3, 2)))]
ax.legend(handles=hc, labels=['bin median\nand IQR', 'no change,\n1:1'], loc='lower left', bbox_to_anchor=(1.02, 0.0),
          fontsize=6, borderaxespad=0, handlelength=1.6)
ax.set_title(f'{len(angles)} passing pieces; median {angles.theta_L1_deg.median():.0f}\u00b0 at L1, {angles.theta_L2_deg.median():.0f}\u00b0 at L2', fontsize=6, loc='left', pad=3)
grid(ax, 'both'); panel(ax, 'c', x=-0.16)
save(fig, __file__)
