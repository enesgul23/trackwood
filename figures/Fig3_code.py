"""Figure 3. Trapping efficiency predicted from the lateral supply of wood."""
import pandas as pd
from matplotlib import colors
from matplotlib.lines import Line2D

from common import *

DATA = Path(__file__).resolve().parent / 'Fig3_data'

runs = pd.read_csv(DATA / 'a_b_runs.csv')
rmse = np.sqrt(np.mean((runs.R_predicted - runs.R_measured) ** 2))
pearson = np.corrcoef(runs.R_predicted, runs.R_measured)[0, 1]


def predicted_efficiency(supply):
    """Equation 2: mean of the capture curve over a lateral supply given at 1001 positions y."""
    y = np.linspace(0, 1, 1001)
    supply = supply(y)
    return np.trapezoid(supply / (1 + np.exp(-(CAP_A + CAP_B * y))), y) / np.trapezoid(supply, y)


R_uniform = predicted_efficiency(np.ones_like)
# supply with a normal distribution between the walls: mean MU, standard deviation SD
MU, SD = np.linspace(0.05, 0.95, 91), np.linspace(0.03, 0.40, 75)
R = np.array([[predicted_efficiency(lambda y: np.exp(-((y - mu) / sd) ** 2 / 2)) for mu in MU] for sd in SD])

fig = plt.figure(figsize=(180 * MM, 74 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.30)

# ---- (a) measured R and predicted R-hat of every run
ax = fig.add_subplot(gs[0])
Ns = sorted(runs.N.unique()); xpos = {n: i for i, n in enumerate(Ns)}
ax.axhline(R_uniform, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
for Q, off in [(40, -0.17), (60, 0.17)]:
    d = runs[runs.Q == Q]
    x = np.array([xpos[n] for n in d.N]) + off
    ax.vlines(x, np.minimum(d.R_measured, d.R_predicted), np.maximum(d.R_measured, d.R_predicted), color=QCOL[Q], lw=0.9, zorder=2)
    ax.scatter(x, d.R_measured, marker=QMK[Q], s=26, color=QCOL[Q], edgecolor='white', lw=0.5, zorder=4)
    ax.scatter(x, d.R_predicted, marker=QMK[Q], s=24, facecolor='white', edgecolor=QCOL[Q], lw=1.0, zorder=3)
    # outline of the open symbol redrawn on top, so that a prediction that coincides with the measurement stays visible
    ax.scatter(x, d.R_predicted, marker=QMK[Q], s=24, facecolor='none', edgecolor=QCOL[Q], lw=1.0, zorder=5)
ax.set_xticks(range(len(Ns))); ax.set_xticklabels([str(n) for n in Ns])
ax.set_xlim(-0.6, len(Ns) - 0.4); ax.set_ylim(0.25, 0.65)
ax.set_xlabel('Number of released pieces, $N$'); ax.set_ylabel('Trapping efficiency, $R$ and $\\hat{R}$')
ax.text(0.02, 0.97, f'$\\hat{{R}}$ against $R$: RMSE = {rmse:.3f}, Pearson correlation {pearson:.2f}', transform=ax.transAxes, fontsize=6, va='top')
hd = [Line2D([], [], marker='o', ls='', color=QCOL[40], mec='white', mew=0.5, ms=5, label='40 L/s'),
      Line2D([], [], marker='s', ls='', color=QCOL[60], mec='white', mew=0.5, ms=5, label='60 L/s'),
      Line2D([], [], marker='o', ls='', color=INK2, mec='white', mew=0.5, ms=5, label='measured $R$ (slit scan)'),
      Line2D([], [], marker='o', ls='', color=INK2, mfc='white', mew=1.0, ms=5, label='predicted $\\hat{R}$ (Equation 2)'),
      Line2D([], [], ls=(0, (3, 2)), lw=0.8, color=MUTED, label=f'uniform lateral supply, $\\hat{{R}}$ = {R_uniform:.2f}'),
      Line2D([], [], marker='|', ls='', ms=9, mew=0.9, color=INK2, label='$R$ and $\\hat{R}$ of the same run')]
ax.legend(handles=[hd[0], hd[2], hd[4], hd[1], hd[3], hd[5]], loc='lower left', ncol=2, fontsize=6, handletextpad=0.3, columnspacing=0.9, handlelength=1.6)
grid(ax, 'y'); panel(ax, 'a', x=-0.11)

# ---- (b) R-hat as a function of the lateral supply
ax = fig.add_subplot(gs[1])
norm = colors.Normalize(0, 1)
pc = ax.pcolormesh(MU, SD, R, cmap=ORANGE_SEQ, norm=norm, shading='gouraud', rasterized=True)
levels = [0.1, 0.3, 0.5, 0.7, 0.9]
cs = ax.contour(MU, SD, R, levels=levels, colors=INK2, linewidths=0.6)
# contour labels at fixed positions on each contour at sigma_y = 0.16, below the run symbols (sigma_y >= 0.226)
lab_pos = []
for lev in levels:
    j = np.argmin(np.abs(SD - 0.16)); row = R[j]
    i = np.where(np.diff(np.sign(row - lev)) != 0)[0][0]
    xl = MU[i] + (lev - row[i]) * (MU[i + 1] - MU[i]) / (row[i + 1] - row[i]); lab_pos.append((xl, SD[j]))
ax.clabel(cs, fmt='%.1f', fontsize=6, inline_spacing=2, manual=lab_pos, colors=TEXT)
for Q in [40, 60]:
    d = runs[runs.Q == Q]
    ax.scatter(d.y_mean, d.y_sd, marker=QMK[Q], s=24, facecolor='white', edgecolor=QCOL[Q], lw=1.1, zorder=5)
ax.plot([0.5], [1 / np.sqrt(12)], marker='*', ms=7, color='white', mec=INK, mew=0.7, zorder=6)
hb = [Line2D([], [], marker='o', ls='', mfc='white', mec=QCOL[40], mew=1.1, ms=5, label='measured run,\n40 L/s'),
      Line2D([], [], marker='s', ls='', mfc='white', mec=QCOL[60], mew=1.1, ms=5, label='measured run,\n60 L/s'),
      Line2D([], [], marker='*', ls='', mfc='white', mec=INK, mew=0.7, ms=7, label='uniform lateral\nsupply')]
ax.legend(handles=hb, loc='lower right', bbox_to_anchor=(1, 0.02), fontsize=6, handletextpad=0.3, handlelength=1.0,
          borderaxespad=0.4)     # placed where no contour line passes
ax.set_xlim(MU[0], MU[-1]); ax.set_ylim(SD[0], SD[-1])
ax.set_xlabel('Mean of the entry positions, $\\mu_y$')
ax.set_ylabel('Standard deviation of the entry positions, $\\sigma_y$')
fig.canvas.draw(); p_ = ax.get_position()
cax = fig.add_axes([p_.x1 + 0.012, p_.y0, 0.010, p_.height])
cb = fig.colorbar(pc, cax=cax); cb.set_label('Predicted trapping efficiency, $\\hat{R}$', fontsize=6.5); cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
for s_ in ['top', 'right']: ax.spines[s_].set_visible(True)
panel(ax, 'b', x=-0.11)
save(fig, __file__)
