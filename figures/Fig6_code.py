"""Figure 6. Frame rate required for tracking floating wood (15 runs, without the water-surface band)."""
import pandas as pd
from matplotlib.lines import Line2D

from common import *

DATA = Path(__file__).resolve().parent / 'Fig6_data'

pieces = pd.read_csv(DATA / 'a_b_c_pieces.csv')                    # d_l = step per update / streamwise box length
counts = pd.read_csv(DATA / 'b_c_counts.csv')
GAMMA = 0.3; RC = (1 - GAMMA) / (1 + GAMMA)                        # overlap threshold; limit of Equation 4 for b = 0
B2 = 0.5                                                           # buffer b of C-BIoU
L10, L50 = 0.0436772, 0.1178135                                    # streamwise box length: 10% shortest and median (m)
TRACKERS = [('Kalman/IoU', INK, 'o', 'Kalman/IoU (primary)'), ('OC-SORT', '#e87ba4', 'D', 'OC-SORT'),
            ('ByteTrack', '#eda100', '^', 'ByteTrack'), ('C-BIoU', GREEN, 's', 'C-BIoU')]
fig = plt.figure(figsize=(180 * MM, 122 * MM))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], hspace=0.42, wspace=0.30)

# ---- (a) share of pieces still counted against d/l
ax = fig.add_subplot(gs[0, 0])
rb = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.2])
ax.axvspan(RC, 1.15, color=PALE, lw=0, zorder=0)
for lab, mfc in [('RF-DETR', None), ('YOLO11m', 'white')]:
    d = pieces[pieces.detector == lab]; grp = d.groupby(pd.cut(d.d_l, rb), observed=False)
    k_, n_ = grp.counted.sum().values, grp.size().values; xc = grp.d_l.median().values
    p, lo, hi = wilson(k_, n_); m = n_ >= 15
    ax.errorbar(xc[m], p[m], yerr=[np.clip(p[m] - lo[m], 0, None), np.clip(hi[m] - p[m], 0, None)], fmt='o-', ms=3.6, lw=0.9,
                color=INK, mfc=mfc or INK, mec=INK, elinewidth=0.7, capsize=0, label=lab)
ax.axvline(RC, color=INK, lw=0.9, ls=(0, (4, 2)))
ax.text(RC + 0.025, 1.0, f'beyond the limit of\nEquation 4 for $b$ = 0,\n$d$/$\\ell$ > {RC:.2f}', fontsize=6, va='top')
ax.set_xlim(0, 1.15); ax.set_ylim(0.2, 1.03)
ax.set_xlabel('Step per update / streamwise box length, $d$/$\\ell$'); ax.set_ylabel('Share of pieces still counted')
ax.legend(loc='lower left', fontsize=6)
grid(ax, 'y'); panel(ax, 'a', x=-0.16)

# ---- (b, c) count ratio at L1 of the four trackers against the frame rate
for pos, detector, pl in [(gs[0, 1], 'RF-DETR', 'b'), (gs[1, 0], 'YOLO11m', 'c')]:
    ax = fig.add_subplot(pos)
    ax.axhspan(0.95, 1.05, color=PALE, lw=0, zorder=0)
    ax.text(11.2, 1.035, 'within 5% of $N$', fontsize=6, color=TEXT, va='center')
    d_l_40 = pieces[(pieces.detector == detector) & (pieces.fps == 39.96)].d_l.values
    for tr, col, mk, lab in TRACKERS:
        c = counts[(counts.detector == detector) & (counts.tracker == tr)]; fps, eta = c.fps.values, c.count_ratio.values
        ax.plot(fps, eta, color=col, lw=0.8, zorder=2)
        ax.plot(fps, eta, mk, ms=4 if mk != 'D' else 3.6, color=col, mec=INK, mew=0.5, zorder=4, ls='')
        if tr in ('Kalman/IoU', 'C-BIoU'):
            lim = RC * (1 + 2 * (B2 if tr == 'C-BIoU' else 0))
            pred = np.array([np.mean(d_l_40 * 39.96 / f < lim) for f in fps]) * eta[0]
            ax.plot(fps, pred, color=col, lw=1.0, ls=(0, (3, 2)), zorder=3)
    ax.set_xscale('log'); tk = [12, 15, 20, 24, 30, 40, 60, 120]
    ax.set_xticks(tk); ax.set_xticklabels([str(v) for v in tk])
    ax.minorticks_off(); ax.set_xlim(10.5, 135); ax.set_ylim(0.58, 1.06)
    ax.set_xlabel('Frame rate (fps)'); ax.set_ylabel('Count ratio at L1, $\\Sigma C$/$\\Sigma N$')
    ax.text(0.97, 0.04, detector, transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5, fontweight='bold')
    if pl == 'b':
        hd = [Line2D([], [], marker=mk, ls='-', lw=0.8, color=col, mec=INK, mew=0.5, ms=4, label=lab) for tr, col, mk, lab in TRACKERS] + \
             [Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 2)), label=f'Equation 4, $b$ = 0 ($d$/$\\ell$ < {RC:.2f})'),
              Line2D([], [], color=GREEN, lw=1.0, ls=(0, (3, 2)), label=f'Equation 4, $b$ = 0.5 ($d$/$\\ell$ < {RC * (1 + 2 * B2):.2f})')]
        ax.legend(handles=hd, loc='lower right', bbox_to_anchor=(1.0, 0.10), fontsize=6, handlelength=2.0)
    grid(ax, 'y'); panel(ax, pl, x=-0.16)

# ---- (d) design chart: minimum frame rate against wood velocity
ax = fig.add_subplot(gs[1, 1])
v = np.logspace(np.log10(0.1), np.log10(5), 100)
ells = [(0.02, '2 cm'), (0.0437, '4.4 cm'), (0.118, '11.8 cm'), (0.5, '0.5 m'), (2.0, '2 m')]
cols = ['#a9a8a3', '#7a7975', '#52514e', '#2b2a28', '#0b0b0b']
nudge = {'11.8 cm': 0.90, '2 m': 0.80}
for (ell, lab), c in zip(ells, cols):
    f = v / (RC * ell)
    ax.plot(v, f, color=c, lw=1.1)
    ax.text(5.0 * 1.04, min(f[-1], 400) * nudge.get(lab, 1.0), f'$\\ell_\\mathrm{{phys}}$ = {lab}', fontsize=6, color=TEXT, va='center', ha='left',
            clip_on=False)
fb = v / (RC * (1 + 2 * B2) * 0.0437)
ax.plot(v, fb, color=GREEN, lw=1.1, ls=(0, (3, 2)))
ax.text(5.0 * 1.04, fb[-1] * 1.12, '$\\ell_\\mathrm{phys}$ = 4.4 cm, $b$ = 0.5', fontsize=6, color=TEXT, va='center', ha='left', clip_on=False)
# frame rates of this study and of published videos
F_FLUME, F_RIVER = 24, 5
ax.axhline(FPS, color=MUTED, lw=0.6, ls=(0, (1, 1.5)))
for va, vb in [(0.1, 0.455), (0.55, 5.0)]:
    ax.plot([va, vb], [F_FLUME, F_FLUME], color=MUTED, lw=0.6, ls=(0, (1, 1.5)))
ax.axhline(F_RIVER, color=MUTED, lw=0.6, ls=(0, (1, 1.5)))
ax.text(0.105, FPS * 1.08, f'this study, {FPS:.0f} fps', fontsize=6, color=TEXT, va='bottom')
ax.text(0.105, F_FLUME * 1.08, f'Welsh et al.\n(2026a), {F_FLUME} fps', fontsize=6, color=TEXT, va='bottom', linespacing=1.1)
ax.text(5.0 * 1.04, F_RIVER * 1.03, f'Ghaffarian et al.\n(2021), {F_RIVER} fps', fontsize=6, color=TEXT, va='bottom', ha='left',
        linespacing=1.1, clip_on=False)
for ell, mk in [(L10, 'o'), (L50, 's')]:
    ax.plot(0.5, 0.5 / (RC * ell), marker=mk, ms=4.5, color=INK, mfc='white', mew=1.0, zorder=5)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.1, 5); ax.set_ylim(0.3, 400)
# label of the circle, parallel to the lines of the chart
fig.canvas.draw()
fc = lambda vv: vv / (RC * L10) / np.sqrt(2)
p1, p2 = ax.transData.transform([(0.6, fc(0.6)), (0.9, fc(0.9))]); ang = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
v0 = 0.545
ax.annotate('', xy=(0.5, 0.5 / (RC * L10)), xytext=(v0, fc(v0)), arrowprops=dict(arrowstyle='-', lw=0.5, shrinkA=0, shrinkB=0))
ax.text(v0 * 1.01, fc(v0 * 1.01), f'{0.5 / (RC * L10):.0f} fps', fontsize=6, ha='left', va='center', rotation=ang, rotation_mode='anchor')
ax.annotate(f'{0.5 / (RC * L50):.0f} fps', xy=(0.5, 0.5 / (RC * L50)), xytext=(0.56, 3.4), fontsize=6, va='center',
            arrowprops=dict(arrowstyle='-', lw=0.5, shrinkA=0, shrinkB=0))
# keys of the symbols and of the line styles
hk = [Line2D([], [], marker='o', ls='', ms=4.5, color=INK, mfc='white', mew=1.0, label='10% shortest boxes'),
      Line2D([], [], marker='s', ls='', ms=4.5, color=INK, mfc='white', mew=1.0, label='median box')]
k1 = ax.legend(handles=hk, loc='upper left', ncol=2, fontsize=6, handlelength=1.0, handletextpad=0.4, columnspacing=1.0,
               borderaxespad=0.15, borderpad=0.2)
ax.add_artist(k1)
hl = [Line2D([], [], color=INK2, lw=1.1, label='$b$ = 0'), Line2D([], [], color=GREEN, lw=1.1, ls=(0, (3, 2)), label='$b$ = 0.5')]
ax.legend(handles=hl, loc='lower right', fontsize=6, handlelength=2.0, borderaxespad=0.2)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.1, 5); ax.set_ylim(0.3, 400)
ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2', '5'])
ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(['1', '3', '10', '30', '100', '300']); ax.minorticks_off()
ax.set_xlabel('Wood velocity, $v$ (m/s)'); ax.set_ylabel('Minimum frame rate (fps)')
grid(ax, 'both'); panel(ax, 'd', x=-0.16)
save(fig, __file__)
