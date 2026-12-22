"""Figure 2. Entry position and outcome of every piece (RF-DETR, all 16 runs)."""
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import *

DATA = Path(__file__).resolve().parent / 'Fig2_data'

pieces = pd.read_csv(DATA / 'a_b_pieces.csv')
runs = pd.read_csv(DATA / 'a_runs.csv').set_index('run')
drift = pd.read_csv(DATA / 'b_drift.csv')
rest = pd.read_csv(DATA / 'c_rest.csv')
WIDTH = 2 * np.log(9) / -CAP_B                                     # 10-90% width of the capture curve
Y10, Y90 = Y50 - WIDTH / 2, Y50 + WIDTH / 2
i = np.nonzero(np.diff(np.sign(drift.V_U0)))[0][0]                 # zero crossing of the drift, linear interpolation
Y_ZERO = np.interp(0, drift.V_U0[i:i + 2], drift.y[i:i + 2])
rng = np.random.default_rng(3)                                     # vertical scatter of the points in (a)


def two_decimals(v):
    return str(Decimal(repr(round(float(v), 9))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))


fig = plt.figure(figsize=(180 * MM, 150 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.25, 1.0], hspace=0.36, wspace=0.30)

# ---- (a) every piece of every run
ax = fig.add_subplot(gs[0, :])
order = runs.sort_values('R').index.tolist()           # lowest R at the top
ax.axvspan(0, 0.5, color=PALE, lw=0, zorder=0)
ax.axvspan(Y10, Y90, color=TRANS, lw=0, zorder=0.5)
ax.axvline(0.5, color=MUTED, lw=0.5, ls=(0, (1, 1.5)), zorder=0.8)      # lateral position of the OSD tip
ax.axvline(Y50, color=INK, lw=0.9, zorder=4)
for i, run in enumerate(order):
    d = pieces[pieces.run == run]
    for outcome, z in [('unknown', 1), ('passed', 2), ('trapped', 2)]:
        e = d[d.outcome == outcome]
        jit = rng.uniform(-0.30, 0.30, len(e))
        ax.scatter(e.y, i + jit, s=4.5 if outcome != 'unknown' else 3.5, color=OUTCOME[outcome], lw=0, zorder=z, rasterized=True,
                   clip_on=False)
    N, Q = int(runs.N[run]), int(runs.Q[run])
    ax.text(-0.012, i, f'$N$ = {N}, {Q} L/s', ha='right', va='center', fontsize=6, color=TEXT)
    ax.text(1.025, i, two_decimals(runs.R[run]), ha='left', va='center', fontsize=6, color=TEXT)
ax.text(1.025, -1.15, '$R$', ha='left', va='center', fontsize=6.5, color=TEXT)
ax.set_ylim(len(order) - 0.5, -0.6)
ax.set_xlim(0, 1); ax.set_yticks([])
ax.spines['left'].set_visible(False)
ax.set_xlabel('Lateral entry position at L1, $y$ = $Y$/$B$')
ax.text(0.25, -1.15, 'obstructed half ($y$ < 0.5)', ha='center', va='center', fontsize=6.3, color=TEXT)
ax.text(0.75, -1.15, 'unobstructed half ($y$ > 0.5)', ha='center', va='center', fontsize=6.3, color=TEXT)
ax.annotate(f'$y_{{50}}$ = {Y50:.3f}', xy=(Y50, -0.6), xytext=(Y50 + 0.035, -1.15), fontsize=6.3, color=TEXT,
            va='center', arrowprops=dict(arrowstyle='-', lw=0.5, color=INK, shrinkA=1, shrinkB=0))
hd = [Line2D([], [], marker='o', ls='', ms=3.5, color=OUTCOME[k], label=lab) for k, lab in
      [('trapped', 'trapped'), ('passed', 'passed'), ('unknown', 'outcome unknown')]] + \
     [Patch(color=TRANS, lw=0, label='10\u201390% transition of the capture curve'),
      Line2D([], [], color=MUTED, lw=0.6, ls=(0, (1, 1.5)), label='lateral position of the OSD tip, $y$ = 0.5')]
ax.legend(handles=hd, loc='upper left', bbox_to_anchor=(0.0, -0.13), ncol=5, fontsize=6.3, handletextpad=0.3, columnspacing=1.0)
panel(ax, 'a', x=-0.10)

# ---- (b) capture curve and the lateral drift at the tip
sub = gs[1, 0].subgridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.10)
axt = fig.add_subplot(sub[0]); axb = fig.add_subplot(sub[1], sharex=axt)
XL = (0.25, 0.75)
d = pieces[pieces.outcome != 'unknown']
eb = np.round(np.arange(0.25, 0.751, 0.025), 3); ec = (eb[:-1] + eb[1:]) / 2
grp = d.groupby(pd.cut(d.y, eb), observed=False)
k_ = grp.outcome.apply(lambda s: (s == 'trapped').sum()).values; n_ = grp.size().values
p, lo, hi = wilson(k_, n_); m = n_ >= 5
for ax_ in (axt, axb):
    ax_.axvspan(Y10, Y90, color=TRANS, lw=0, zorder=0)
    ax_.axvline(Y50, color=INK, lw=0.9, zorder=1)
yy = np.linspace(*XL, 400)
axt.plot(yy, 1 / (1 + np.exp(-(CAP_A + CAP_B * yy))), color=INK, lw=1.1, zorder=3, label='capture curve (Equation 1)')
axt.errorbar(ec[m], p[m], yerr=[np.clip(p[m] - lo[m], 0, None), np.clip(hi[m] - p[m], 0, None)], fmt='o', ms=3.2,
             color=ORANGE, mec='white', mew=0.4, elinewidth=0.7, capsize=0, zorder=4, label='share trapped,\nWilson score 95% interval')
axt.set_ylim(-0.04, 1.04); axt.set_ylabel('Share trapped, $P_\\mathrm{t}$')
axt.legend(loc='upper right', bbox_to_anchor=(1.0, 0.97), fontsize=6, handlelength=1.5, borderaxespad=0.2)
plt.setp(axt.get_xticklabels(), visible=False)
grid(axt, 'y'); panel(axt, 'b', x=-0.13)
axt.text(0.258, 0.30, f'$y_{{50}}$ = {Y50:.3f}\n10\u201390% width\n{WIDTH:.2f}$B$ = {WIDTH * 120:.0f} cm', fontsize=6, color=TEXT, va='center',
         linespacing=1.25)

axb.axhline(0, color=INK2, lw=0.6)
axb.fill_between(drift.y, drift.V_U0_low, drift.V_U0_high, color=VIOLET, alpha=0.18, lw=0, step=None)
axb.plot(drift.y, drift.V_U0, color=VIOLET, lw=1.2, marker='o', ms=2.8, mec='white', mew=0.3)
axb.plot([Y_ZERO], [0], marker='D', ms=4.5, color=INK, mfc='white', mew=0.9, zorder=5)
axb.annotate(f'$V$ = 0 at $y$ = {Y_ZERO:.3f}', xy=(Y_ZERO, 0), xytext=(0.29, 0.040), fontsize=6, color=TEXT,
             arrowprops=dict(arrowstyle='-', lw=0.5, color=INK, shrinkA=1, shrinkB=0))
axb.text(0.262, -0.045, 'drift toward the OSD side', fontsize=6, color=TEXT, va='center')
axb.text(0.738, 0.077, 'drift toward the unobstructed side', fontsize=6, color=TEXT, va='center', ha='right')
axb.set_ylim(-0.065, 0.088)
axb.set_xlim(*XL)
axb.set_ylabel('$V$/$U_0$ just upstream\nof the tip')
axb.set_xlabel('Lateral position, $y$ = $Y$/$B$ (upper panel: entry position at L1)')
grid(axb, 'y')

# ---- (c) where trapped pieces came to rest
ax = fig.add_subplot(gs[1, 1])
ax.scatter(rest.y, rest.xi, s=6, color=ORANGE, alpha=0.75, lw=0, zorder=3, rasterized=True)
xx = np.linspace(0, 0.5, 50)
E0, E1 = OSD_Y
ax.plot(xx, (E0 - xx) / (E0 - E1), color=INK, lw=1.0, ls=(0, (4, 2)), zorder=4)
bb = np.arange(0, 0.501, 0.05); bc = (bb[:-1] + bb[1:]) / 2
g = rest.groupby(pd.cut(rest.y, bb), observed=False).xi
med, q1, q3, nn = g.median().values, g.quantile(.25).values, g.quantile(.75).values, g.size().values
ok = nn >= 10
ax.errorbar(bc[ok], med[ok], yerr=[med[ok] - q1[ok], q3[ok] - med[ok]], fmt='s', ms=3.6, color=INK, mfc='white', mew=0.9, elinewidth=0.8, capsize=0, zorder=5)
ax.set_xlim(0, 0.64); ax.set_ylim(-0.03, 1.03)
ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
ax.set_xlabel('Lateral entry position at L1, $y$ = $Y$/$B$')
ax.set_ylabel('Rest position along the OSD, $\\xi$\n(0 = tip, 1 = root)')
eh = ax.errorbar([np.nan], [np.nan], yerr=[[np.nan], [np.nan]], fmt='s', ms=3.6, color=INK, mfc='white', mew=0.9, elinewidth=0.8,
                 capsize=0, label='bin median\nand IQR')          # legend handle only (no data)
ax.legend(handles=[Line2D([], [], marker='o', ls='', ms=3.5, color=ORANGE, label=f'trapped piece\n({len(rest)} in total)'), eh,
                   Line2D([], [], ls=(0, (4, 2)), lw=1.0, color=INK, label='path parallel\nto the walls')],
          loc='upper right', fontsize=6, handletextpad=0.4, handlelength=1.5, borderaxespad=0.2)
grid(ax, 'both'); panel(ax, 'c', x=-0.16)
fig.align_ylabels([axt, axb])
save(fig, __file__)
