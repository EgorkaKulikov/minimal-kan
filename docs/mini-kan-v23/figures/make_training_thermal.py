"""Render the ML-R58 training and thermal illustrations without fitting models.

TARGET: training_scheme and thermal_experiment (vector PDF and editable SVG).
APPLICABLE SKILLS: corpus-consistency, math-sanity-check, post-edit-verification.
CHECKLIST AFTER EDIT: §4 labels/branches; archive hashes, balanced coverage and
selected pairs; thermal limits; readable 150 mm page; untouched manuscript.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
MM = 1 / 25.4
BLUE, ORANGE, GREEN = '#0072B2', '#D55E00', '#009E73'
INK, GRAY, LIGHT = '#202326', '#595F64', '#F2F4F5'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 9, 'mathtext.fontset': 'dejavusans',
         'pdf.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'ml-r58',
         'axes.labelsize': 8.5, 'axes.titlesize': 9, 'xtick.labelsize': 8.5,
         'ytick.labelsize': 8.5, 'axes.linewidth': .65, 'axes.unicode_minus': True}
NAMES = ('B', 'T4', 'T8', 'T12', 'H2', 'H4', 'H8', 'EP(2,6)', 'EP(4,10)')
SOURCES = (
    ('initial_results.csv', '8fc5c3df62fa81aac12af302543020c17de83a186c0eb33cf9ec67dec4d0544c', 2026120900),
    ('confirmatory_results.csv', '83aa7b71808b85c1ee8e3b22c814a44e577a678eacc7a21e61ba772684e2e471', 2026120910),
)


def write_formats(fig, directory, name):
    fig.savefig(directory / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(directory / f'{name}.svg', metadata={'Date': None})
    plt.close(fig)


def selected_pairs(data_dir):
    all_counts, by_series = Counter(), {}
    for name, sha, first_seed in SOURCES:
        path = data_dir / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f'Checksum mismatch: {path}')
        relevant = {}
        with path.open(newline='', encoding='utf8') as stream:
            for row in csv.DictReader(stream):
                if row['mode'] != 'MS_independent':
                    continue
                key = int(row['seed']), row['scale'], float(row['k'])
                codes = float(row['shape1']), float(row['shape2'])
                if key in relevant or not all(c.is_integer() and 0 <= c < len(NAMES) for c in codes):
                    raise ValueError(f'Invalid archive row: {key}, {codes}')
                relevant[key] = tuple(NAMES[int(c)] for c in codes)
        expected = {(seed, scale, k) for seed in range(first_seed, first_seed + 10)
                    for scale in ('equal_variance', 'original') for k in (.5, 1., 2.)}
        if relevant.keys() != expected:
            raise ValueError(f'Unbalanced archived runs: {path}')
        counts = Counter(relevant.values())
        all_counts.update(counts)
        by_series[name] = {f'{p[0]} / {p[1]}': n for p, n in sorted(counts.items())}
    first, second = Counter(), Counter()
    for (t, h), n in all_counts.items():
        first[t] += n
        second[h] += n
    return first, second, by_series


def oscillatory(x):
    u = (x + 1) / 2
    return np.sin(2 * np.pi * u) + .25 * np.sin(4 * np.pi * u + .3)


def thermal(x, k):
    # Residual to the stationary first-mass temperature; §5.3.2 and run.py:48–52.
    rates, v = np.linalg.eigh([[1 + k, -k], [-k, .5 + k]])
    weights = v[0] ** 2 / rates
    return 2 * (np.exp(-2 * (x[:, None] + 1) * rates) @ weights) / weights.sum()


def training_scheme(directory):
    from matplotlib.path import Path as PlotPath

    fig = plt.figure(figsize=(150 * MM, 110 * MM))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 150), ylim=(0, 110))
    ax.axis('off')

    def text(x, y, s, size=8.5, color=INK, align='center', weight='normal'):
        ax.text(x, y, s, fontsize=size, color=color, ha=align, va='center',
                linespacing=1.15, fontweight=weight)

    def box(x, y, w, h, s, edge=GRAY, face='#FFFFFF'):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge,
                               linewidth=.85, zorder=2))
        text(x + w / 2, y + h / 2, s)

    def arrow(*points, color=GRAY, dashed=False):
        ax.add_patch(FancyArrowPatch(path=PlotPath(points), arrowstyle='-|>',
                                    mutation_scale=8, lw=.9, color=color,
                                    linestyle='--' if dashed else '-', zorder=3))

    text(4, 106, '(a)  Generating-space selection', size=10, align='left', weight='bold')
    text(4, 100, 'Search output spaces or change the space on one inner edge',
         align='left')
    for x, s in [(4, 'Space\nconfiguration'), (41, 'Fit with\nfixed bases'),
                 (78, 'Validation\nerror'), (115, 'Best among\ncandidates')]:
        box(x, 80, 31, 14, s, edge=BLUE, face='#EDF5FA')
    for x in (35, 72, 109):
        arrow((x + .8, 87), (x + 5.1, 87), color=BLUE)
    ax.add_patch(Rectangle((4, 4), 142, 67, facecolor=LIGHT, edgecolor='#C7CCD0', lw=.7))
    arrow((56.5, 79), (56.5, 71.5), color=BLUE)
    text(7, 65, '(b)  Fit with a fixed configuration', size=10, align='left', weight='bold')
    ax.plot([46, 46], [9, 59], color='#C7CCD0', lw=.7)
    text(25, 54.5, 'Fixed inner\nfunctions')
    text(50, 54.5, 'Variable projection for the first layer', align='left', weight='bold')
    box(8, 34, 34, 13, 'Output basis\nin fixed\ncoordinates')
    arrow((25, 33.4), (25, 28.5))
    box(8, 13, 34, 15, 'Linear fit of\noutput\ncoefficients')
    box(50, 35, 23, 13, 'First layer\n' + r'$\theta$', edge=BLUE)
    box(77, 35, 27, 13, 'Output basis\n' + r'$B(\theta)$', edge=BLUE)
    box(108, 35, 34, 13, r'Penalized LS $\eta$' + '\n' + r'$c(\theta)$', edge=ORANGE)
    arrow((73.5, 41.5), (76.5, 41.5))
    arrow((104.5, 41.5), (107.5, 41.5))
    arrow((125, 34.4), (125, 31.6))
    box(101, 13, 41, 18, 'Reduced\nobjective\n' + r'$\|r\|_2^2/2$ + penalties' + '\non first layer', edge=ORANGE)
    arrow((100.5, 21.5), (96.5, 21.5))
    box(50, 14, 46, 15, 'Update only ' + r'$\theta$' + '\nSLSQP in experiment\nlinear constraints', edge=BLUE)
    arrow((73, 13.4), (73, 8), (48, 8), (48, 41.5), (49.6, 41.5), color=BLUE, dashed=True)
    text(77, 8, 'Next fit iteration', align='left')
    write_formats(fig, directory, 'training_scheme')


def thermal_experiment(directory, data_dir):
    first, second, by_series = selected_pairs(data_dir)
    if first != {'T4': 120} or second != {'EP(2,6)': 116, 'H2': 3, 'H4': 1}:
        raise ValueError(f'Selections differ from the §5.3.2 archives: {first}, {second}')
    fig = plt.figure(figsize=(150 * MM, 83 * MM))

    def axes_mm(x, y, w, h):
        return fig.add_axes((x / 150, y / 83, w / 150, h / 83))

    def label(x, y, s, **kwargs):
        fig.text(x / 150, y / 83, s, fontsize=kwargs.pop('fontsize', 8.5),
                 va='center', **kwargs)

    label(3, 78, '(a)  Components', fontsize=9.5, fontweight='bold')
    label(53, 78, '(b)  Observed sum', fontsize=9.5, fontweight='bold')
    label(105, 78, '(c)  Selected spaces', fontsize=9, fontweight='bold')
    label(3, 72, r'Example: $k=1,\; a_1=1$')
    label(53, 72, r'$f(x_1,x_2)=g(x_1)+h_1(x_2)$')
    label(108, 72, 'Both series, 120 runs')
    x = np.linspace(-1, 1, 301)
    g, h = oscillatory(x), thermal(x, 1)
    if not np.all(np.isfinite(g + h)) or not np.isclose(h[0], 2) or not np.all(np.diff(h) < 0):
        raise ValueError('Invalid thermal trace')
    for y, values, symbol, xname, color, ticks in (
        (45, g, r'$g(x_1)$', r'$x_1$', BLUE, (-1, 0, 1)),
        (13, h, r'$h_1(x_2)$', r'$x_2$', ORANGE, (0, 1, 2)),
    ):
        ax = axes_mm(12, y, 34, 20)
        ax.plot(x, values, color=color, lw=1.55, ls='-' if color == BLUE else '--')
        ax.axhline(0, lw=.6, color='#BBC1C5', zorder=0)
        ax.set(xlim=(-1, 1), xticks=(-1, 0, 1), yticks=ticks)
        ax.set_xlabel(xname, labelpad=0)
        ax.set_ylabel(symbol, labelpad=2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=2.4, pad=2)

    ax = axes_mm(61, 24, 39, 39)
    z = h[:, None] + g[None, :]
    levels = np.arange(-1.5, 3.51, .25)
    if not levels[0] < z.min() <= z.max() < levels[-1]:
        raise ValueError('Unexpected clipping of the field')
    filled = ax.contourf(x, x, z, levels=levels, cmap='cividis')
    lines = ax.contour(x, x, z, levels=(-1, 0, 1, 2, 2.5),
                       colors=('#FFF', '#FFF', '#FFF', INK, INK), linewidths=.60, linestyles='solid')
    positions = ((.58, .63), (.10, .54), (-.77, .08), (-.55, -.68), (-.70, -.88))
    for level, center in zip(lines.levels, positions):
        ax.clabel(lines, levels=[level], fmt='%g', fontsize=8, inline=True, manual=[center])
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=(-1, 0, 1), yticks=(-1, 0, 1), aspect='equal')
    ax.set(xlabel=r'$x_1$', ylabel=r'$x_2$')
    ax.xaxis.labelpad = 0
    ax.yaxis.labelpad = 1
    ax.tick_params(length=2.4, pad=2)
    cbar = fig.colorbar(filled, cax=axes_mm(62, 10, 37, 2.5), orientation='horizontal',
                        ticks=(-1, 0, 1, 2, 3))
    cbar.ax.tick_params(labelsize=8.5, pad=1, length=2)
    cbar.outline.set_linewidth(.5)

    freq = axes_mm(108, 11, 40, 55)
    freq.set(xlim=(0, 40), ylim=(0, 55))
    freq.axis('off')
    freq.text(0, 50, r'Oscillatory edge ($x_1$)', ha='left', va='center', fontsize=8.5)
    freq.text(0, 30, r'Thermal edge ($x_2$)', ha='left', va='center', fontsize=8.5)
    choices = (
        (40, r'$T_4$', first['T4'], BLUE, ''),
        (20, r'$\mathrm{EP}(2,6)$', second['EP(2,6)'], GREEN, ''),
        (10, r'$H_2$, $H_4$', second['H2'] + second['H4'], ORANGE, '//'),
    )
    for y, s, n, color, hatch in choices:
        freq.text(0, y, s, ha='left', va='center', fontsize=8.5)
        freq.add_patch(Rectangle((15, y - 2.0), 12, 4, facecolor=LIGHT, edgecolor='#CFD4D7', lw=.5))
        freq.add_patch(Rectangle((15, y - 2.0), 12 * n / 120, 4,
                                 facecolor=color, edgecolor=color, hatch=hatch, lw=.5))
        freq.text(40, y, f'{n}/120', ha='right', va='center', fontsize=8.5)
    label(3, 3.1, 'Only values of the sum are used for fitting, not its components.')
    write_formats(fig, directory, 'thermal_experiment')
    evidence = {'k': 1, 'a1': 1, 'grid_size': len(x), 'sum_min': float(z.min()), 'sum_max': float(z.max()),
                'runs': sum(first.values()), 'oscillatory_edge': dict(first), 'thermal_edge': dict(second),
                'archive_counts': by_series}
    (directory / 'thermal-selections.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=HERE.parents[2] / 'experiments/section7-controls')
    p.add_argument('--output-dir', type=Path, default=HERE)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        training_scheme(args.output_dir)
        thermal_experiment(args.output_dir, args.data_dir)


if __name__ == '__main__':
    main()
