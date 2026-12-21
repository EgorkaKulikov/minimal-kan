"""Render the snapshot on its original nodes. Arrays use axes (x1, x2)."""
import numpy as np
from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

MM = 25.4
ROW_LABELS = ('Matched', 'Detuned')
MODEL_LABELS = ('(1) Common\noutput', '(2) Input $B$',
                '(3) Reselect\npair', '(4) Fixed\npair')


def error_figure(x1, x2, error, relative=False):
    if relative:
        fields = np.log10(error[:, 1:] / error[:, :1])
        assert np.abs(fields).max() < 3.5
        norm = TwoSlopeNorm(vmin=-3.5, vcenter=0, vmax=3.5)
        cmap = LinearSegmentedColormap.from_list('gain-loss', [
            (0, '#004870'), (2.5/7, '#73b4d8'), (.5, '#f5f5f5'),
            (4.5/7, '#e58c58'), (1, '#a94200')])
        titles = ('(2) Input $B$', '(3) Reselect\npair', '(4) Fixed\npair')
        scale_ticks = np.arange(-3, 4)
        scale_label = r'$R=\log_{10}(E_j/E_1)$; $E_1$ — median absolute error for model (1)'
        positive_hatch = '////////'
    else:
        fields = error
        norm = LogNorm(vmin=5e-7, vmax=5e-2)
        assert norm.vmin < error.min() <= error.max() < norm.vmax
        cmap = 'cividis'
        titles = MODEL_LABELS
        scale_ticks = 5. * 10. ** np.arange(-7, -1)
        scale_label = r'$E$: median absolute error (log scale)'
    assert len(titles) == fields.shape[1]
    fig = Figure(figsize=(150/MM, (112 if relative else 100)/MM))
    grid = fig.add_gridspec(2, len(titles), left=.154, right=.98,
                           bottom=.252, top=.923, wspace=.10 if relative else .19, hspace=.11)
    extent = (*(x1[[0, -1]] + np.array([-1, 1])*(x1[1]-x1[0])/2),
              *(x2[[0, -1]] + np.array([-1, 1])*(x2[1]-x2[0])/2))
    for row in range(2):
        for col, title in enumerate(titles):
            ax = fig.add_subplot(grid[row, col])
            z = fields[row, col].T
            im = ax.imshow(z, origin='lower', extent=extent, cmap=cmap, norm=norm,
                           interpolation='none', aspect='equal')
            ax.set(xlim=extent[:2], ylim=extent[2:], xticks=(-1, 0, 1), yticks=(-1, 0, 1))
            if relative:
                if z.max() > 0:
                    with rc_context({'hatch.color': '#333333', 'hatch.linewidth': .50}):
                        ax.contourf(x1, x2, z, levels=(0, norm.vmax),
                                    colors='none', hatches=(positive_hatch,), zorder=2)
                if z.min() < 0 < z.max():
                    ax.contour(x1, x2, z, levels=(0,), colors='#333333',
                               linewidths=.35, zorder=3)
            ax.tick_params(labelbottom=row == 1, labelleft=col == 0, direction='out', pad=2, length=2)
            if row == 0:
                ax.set_title(title, pad=3)
            if col == 0:
                ax.set_ylabel(ROW_LABELS[row], labelpad=4)
    fig.text(.566, .181, '$x_1$', ha='center')
    fig.text(.042, .59, '$x_2$', ha='center', va='center', rotation=90)
    scale = fig.add_axes([.177, .134 if relative else .108, .778, .033])
    bar = fig.colorbar(im, cax=scale, ticks=scale_ticks, orientation='horizontal')
    if not relative:
        bar.set_ticks(scale_ticks, labels=[rf'$5\cdot 10^{{{k}}}$' for k in range(-7, -1)])
    scale.tick_params(pad=2, length=2)
    scale.minorticks_off()
    if relative:
        fig.text(.566, .061, scale_label, ha='center')
        keys = [Line2D([], [], color='#333333', linewidth=.35),
                Patch(facecolor='none', edgecolor='#333333', linewidth=.35,
                      hatch=positive_hatch)]
        fig.legend(keys, [r'$R=0$: equal errors', r'$R>0$: higher error'],
                   loc='lower center', bbox_to_anchor=(.566, .002), ncols=2,
                   fontsize=8.5, frameon=False)
    else:
        fig.text(.566, .023, scale_label, ha='center')
    return fig
