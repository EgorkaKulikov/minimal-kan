"""Vector panels for coefficient ratios and selected Concrete spaces."""
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter

MM = 25.4
BLUE, ORANGE, GREEN = '#0072B2', '#D55E00', '#009E73'


def ratio_figure(data):
    fig = Figure(figsize=(150/MM, 103/MM))
    grid = fig.add_gridspec(2, 2, left=.15, right=.98, bottom=.149, top=.81,
                           wspace=.12, hspace=.39)
    omega = (3.827, 8.526, 15.4)
    bands = ('low', 'mid', 'high')
    titles = ('(a) Sine + kink', '(b) Sine + peak',
              '(c) Damped sine + kink', '(d) Damped sine + peak')
    specs = [(1e-3, BLUE, 'o', '-', r'$10^{-3}$'),
             (1e-5, ORANGE, 's', '--', r'$10^{-5}$')]
    for j, (code, title) in enumerate(zip(('hk', 'hp', 'dk', 'dp'), titles)):
        ax = fig.add_subplot(grid[j//2, j%2])
        ax.set_title(title, loc='left', pad=3)
        ax.axhline(1, color='#626262', linewidth=1.05, zorder=1)
        for eps, color, marker, line, label in specs:
            ax.plot(omega, [data[(f'c_{code}_{b}', eps)] for b in bands],
                    color=color, marker=marker, linestyle=line, lw=1.2, ms=4.5,
                    markerfacecolor=color if eps == 1e-3 else 'white', label=label)
        ax.set(xlim=(3.05, 16.25), ylim=(.85, 2.14), xticks=omega, yticks=(1., 1.5, 2.))
        ax.set_xticks(omega, ('3.827', '8.526', '15.4'))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.1f}'))
        ax.tick_params(labelleft=j%2 == 0, labelbottom=j//2 == 1, direction='out', pad=2, length=2.5)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    fig.legend([Line2D([], [], color=c, marker=m, linestyle=s,
                       markerfacecolor=c if e == 1e-3 else 'white', lw=1.2, ms=4.5)
                for e,c,m,s,_ in specs], [s[-1] for s in specs], title=r'Tolerance $\varepsilon$',
               loc='upper center', bbox_to_anchor=(.56, .996), ncols=2, frameon=False,
               borderaxespad=.1, fontsize=9, title_fontsize=8.5)
    fig.text(.558, .043, r'Frequency $\omega$', ha='center')
    fig.text(.037, .48, r'$P_\varepsilon(B)\,/\,P_\varepsilon(\text{Mini-KAN})$',
             rotation=90, va='center', ha='center')
    return fig


PALETTE = {'E-': ('#d3e7f4', '$E_-$'), 'E+': ('#d3e7f4', '$E_+$'),
           'H1': ('#f6dcc9', '$H_1$'), 'H2': ('#f6dcc9', '$H_2$'), 'T2': ('#ccebe3', '$T_2$')}
FEATURES = ('Cement', 'Slag', 'Fly ash', 'Water', 'Super-\nplasticizer', 'Coarse\naggregate',
            'Fine\naggregate', 'Age')


def concrete_figure(independent, common):
    fig = Figure(figsize=(150/MM, 79/MM))
    ax = fig.add_axes([.02, .12, .963, .86], xlim=(0, 9.83), ylim=(-.05, 7.9))
    ax.set_axis_off()
    ax.text(4.56, 7.52, 'Independent selection', ha='center')
    ax.text(9.20, 7.52, 'Common', ha='center')
    ax.text(9.20, 7.03, 'choice', ha='center')
    ax.text(.25, 7.57, 'Fold', ha='center', va='center', fontsize=8.4)
    ax.plot([8.65, 8.65], [.71, 7.82], color='#707070', linewidth=.55)
    for c, label in enumerate(FEATURES):
        ax.text(1.01+c*1.015, 6.23, label, ha='center', va='center', fontsize=8.4, linespacing=1.02)
    for r, (row, shared) in enumerate(zip(independent, common, strict=True)):
        y = 5.21-r
        ax.text(.25, y, str(r+1), ha='center', va='center')
        for x, val in zip([1.01+c*1.015 for c in range(8)]+[9.20], [*row, shared], strict=True):
            color, label = PALETTE[val]
            ax.add_patch(Rectangle((x-.475, y-.44), .95, .88, facecolor=color, linewidth=0))
            ax.text(x, y, label, ha='center', va='center', fontsize=9.5)
    fig.legend([Patch(facecolor=PALETTE[k][0]) for k in ('E-', 'H1', 'T2')],
               ['Exponential', 'Hyperbolic', 'Trigonometric'],
               loc='lower center', bbox_to_anchor=(.52,.032), ncols=3, frameon=False,
               handlelength=1.1, columnspacing=1.15, fontsize=8.5)
    return fig
