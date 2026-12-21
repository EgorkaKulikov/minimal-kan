"""TARGET: basis.pdf and architecture.pdf, with editable SVGs.
APPLICABLE SKILLS: corpus-consistency, post-edit-verification, math-sanity-check.
CHECKLIST AFTER EDIT: match §3 and legacy panels; check values, edge assignments,
fonts, and both outputs at print width. Do not modify the manuscript.
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

WIDTH_MM = 150
INK = '#262626'
GRAY = '#585858'
RULE = '#c8c8c8'
STYLES = {
    'B': ('#0072B2', '-'),
    'T': ('#D55E00', (0, (4.4, 2.0))),
    'H': ('#009E73', (0, (5.0, 2.0, 1.0, 2.0))),
}


def frame(family, frequency, x, derivative=False):
    """Return phi(x) or its first derivative, as columns."""
    x = np.asarray(x, dtype=float)
    one, zero = np.ones_like(x), np.zeros_like(x)
    if family == 'B':
        values = (zero, one, 2*x) if derivative else (one, x, x*x)
    elif family == 'T':
        s, c = np.sin(frequency*x), np.cos(frequency*x)
        values = (zero, frequency*c, -frequency*s) if derivative else (one, s, c)
    elif family == 'H':
        s, c = np.sinh(frequency*x), np.cosh(frequency*x)
        values = (zero, frequency*c, frequency*s) if derivative else (one, s, c)
    else:
        raise ValueError(family)
    return np.stack(values)


def splines(family, frequency, knots, t, *, derivative=False):
    """Compute all n+2 basis functions at t via eqs. (2)–(4) of §3.1."""
    h = knots[1] - knots[0]
    n = len(knots) - 1
    t = np.asarray(t)
    if not np.allclose(np.diff(knots), h) or not ((knots[0] <= t) & (t <= knots[-1])).all():
        raise ValueError('Expected a uniform grid and evaluation on its working interval')
    # Uniform grid and shift-invariant frames: one local matrix (§3.4).
    # Three columns j=k-2,k-1,k use the nodes x_{j+1}, x_{j+2}.
    x = h*np.arange(-1, 3)
    phi = frame(family, frequency, x)
    dphi = frame(family, frequency, x, derivative=True)
    d = np.cross(phi.T, dphi.T).T
    num = np.sum(d[:, 1:]*phi[:, :3], axis=0)
    den = np.sum(d[:, 1:]*dphi[:, :3], axis=0)
    if (den == 0).any():
        raise ValueError('Zero denominator in the chain')
    chain = phi[:, :3] - dphi[:, :3]*(num/den)
    cell = np.minimum(np.searchsorted(knots, t, side='right') - 1, n-1)
    out = np.zeros((n+2, t.size))
    for k in range(n):
        at = cell == k
        if np.any(at):
            out[k:k+3, at] = np.linalg.solve(
                chain, frame(family, frequency, t[at]-knots[k], derivative)
            )
    return out


def configure():
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9,
        'mathtext.fontset': 'dejavusans', 'axes.titlesize': 10,
        'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'legend.fontsize': 8.5, 'axes.linewidth': 0.65,
        'axes.edgecolor': INK, 'text.color': INK, 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'mini-kan-ml-r58',
    })


def make_basis():
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH_MM/25.4, 63/25.4))
    fig.subplots_adjust(left=.087, right=.986, bottom=.214, top=.84, wspace=.28)
    for ax in (left, right):
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_ylim(-.015, 1.09)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.tick_params(length=3)
    u = np.linspace(0, 3, 601)
    for knot in range(4):
        left.axvline(knot, color=RULE, lw=.55, zorder=0)
    for family, label in zip(STYLES, (r'$B$', r'$T_\gamma$', r'$H_\kappa$')):
        color, ls = STYLES[family]
        # Row 2 corresponds to j=0, supported on [x_0, x_3]. Use h=1.
        y = splines(family, 2, np.arange(4, dtype=float), u)[2]
        left.plot(u, y, color=color, ls=ls, lw=1.55, label=label)
    left.set(title='(a) Support of one function', xlabel=r'$(t-x_j)/h$',
             ylabel=r'$\omega_j(t)$', xticks=[0, 1, 2, 3], xlim=(-.05, 3.05))
    left.legend(loc='upper right', frameon=False, handlelength=1.75, handletextpad=.35)
    v = np.linspace(0, 1, 201)
    local = splines('T', 2, np.array([0., 1.]), v)
    for y, style, label in zip(local, ('B', 'T', 'H'),
                               (r'$\omega_{k-2}$', r'$\omega_{k-1}$', r'$\omega_k$')):
        color, ls = STYLES[style]
        right.plot(v, y, color=color, ls=ls, lw=1.55, label=label)
    right.plot(v, local.sum(axis=0), color=GRAY, ls=':', lw=1.3, label='Sum')
    right.set(title='(b) Three active functions', xlabel=r'$(t-x_k)/h$',
              ylabel='Value', xticks=[0, .5, 1], xlim=(-.025, 1.025))
    right.legend(ncol=2, loc='upper center', bbox_to_anchor=(.5, .92),
                 frameon=False, columnspacing=.8, handlelength=1.45, handletextpad=.35)
    return fig


# Keys are (input, output); both panels have exactly the same directed edges.
COMMON = {(1, 1): 'B', (2, 2): 'B', (1, 2): 'B', (2, 1): 'B'}
SEPARATE = {**COMMON, (1, 2): 'T', (2, 1): 'H'}
MATH_LABELS = {'B': r'$B$', 'T': r'$T_3$', 'H': r'$H_3$'}


def draw_inset(ax, u, curves, center, family, *, label_below):
    cx, cy = center
    w, h = .227, .137
    left, lower = cx - w/2, cy - h/2
    color, ls = STYLES[family]
    # Interrupt the connector only behind its own sparkline.
    ax.add_patch(Rectangle((left-.012, lower-.016), w+.024, h+.032,
                           facecolor='white', edgecolor='none', zorder=3))
    for knot in range(4):
        x = left + knot*w/3
        ax.plot([x, x], [lower, lower+h], color=RULE, lw=.48, zorder=4)
    ax.plot([left, left+w], [lower, lower], color=GRAY, lw=.55, zorder=4)
    for y in curves:
        ax.plot(left+u*w, lower+y*h, color=color, ls=ls, lw=1.03, zorder=5)
    label_y = lower-.017 if label_below else lower+h+.013
    ax.text(cx, label_y, MATH_LABELS[family], ha='center',
            va='top' if label_below else 'bottom', fontsize=10, zorder=6)


def draw_layer(ax, title, assignment, u, curves):
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect='auto')
    ax.axis('off')
    ax.set_title(title, pad=3)
    y = {1: .77, 2: .21}
    x_in, x_out = .087, .902
    center = {(1, 1): .50, (2, 2): .50, (1, 2): .27, (2, 1): .73}
    # Lay the ascending diagonal first, then draw the other over it with a
    # narrow white clearance: an overpass, never an extra node.
    for i, j in ((1, 1), (2, 2), (2, 1), (1, 2)):
        color, ls = STYLES[assignment[i, j]]
        edge = FancyArrowPatch((x_in, y[i]), (x_out, y[j]), arrowstyle='-|>',
                               mutation_scale=7.5, shrinkA=5.4, shrinkB=7.4,
                               linewidth=1.2, linestyle=ls, color=color, zorder=2)
        if (i, j) == (1, 2):
            edge.set_path_effects([patheffects.Stroke(linewidth=3.4, foreground='white'),
                                   patheffects.Normal()])
        ax.add_patch(edge)
    for (i, j), family in assignment.items():
        cx = center[i, j]
        frac = (cx-x_in)/(x_out-x_in)
        draw_inset(ax, u, curves[family], (cx, (1-frac)*y[i]+frac*y[j]), family,
                   label_below=i != j)
    # Screen-space scatter diameters remain round under unequal x/y scales.
    for k in (1, 2):
        ax.scatter([x_in, x_out], [y[k], y[k]], s=[86, 144], facecolors='white',
                   edgecolors=INK, linewidths=.85, zorder=7)
        ax.text(x_in-.036, y[k], rf'$x_{k}$', ha='right', va='center', fontsize=10)
        ax.text(x_out, y[k], r'$\Sigma$', ha='center', va='center', zorder=8, fontsize=8)
        ax.text(x_out+.044, y[k], rf'$z_{k}$', ha='left', va='center', fontsize=10)


def make_architecture():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_MM/25.4, 61/25.4))
    fig.subplots_adjust(left=.035, right=.97, bottom=.105, top=.865, wspace=.095)
    knots = np.linspace(-1, 1, 4)
    t = np.linspace(-1, 1, 451)
    u = (t+1)/2
    curves = {family: splines(family, 3, knots, t) for family in STYLES}
    draw_layer(axes[0], '(a) Common space', COMMON, u, curves)
    draw_layer(axes[1], '(b) Independent selection', SEPARATE, u, curves)
    fig.add_artist(Line2D([.5, .5], [.17, .963], transform=fig.transFigure,
                          color=RULE, lw=.65))
    legend = [Line2D([0, 1], [0, 0], color=STYLES[family][0], ls=STYLES[family][1],
                     lw=1.45, label=MATH_LABELS[family]+' — '+label)
              for family, label in zip(STYLES, ('polynomial', 'trigonometric',
                                                 'hyperbolic'))]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .025),
               ncol=3, frameon=False, handlelength=1.75, handletextpad=.35, columnspacing=1.1)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure()
    for name, plot in (('basis', make_basis), ('architecture', make_architecture)):
        fig = plot()
        fig.savefig(args.output_dir/f'{name}.pdf', metadata={'CreationDate': None})
        fig.savefig(args.output_dir/f'{name}.svg', metadata={'Date': None})
        plt.close(fig)


if __name__ == '__main__':
    main()
