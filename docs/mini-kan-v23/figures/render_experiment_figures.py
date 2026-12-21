#!/usr/bin/env python3
"""TARGET: experimental figures only for Mini-KAN (ML-R58).

APPLICABLE SKILLS: corpus consistency and numerical sanity (frozen archives).
CHECKLIST AFTER EDIT: hash inputs; verify keys, axes, panel order and scales;
inspect 150-mm PDFs; compare coefficient and Concrete records to Tables 2 and 7.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text

from plot_experiment_inputs import coefficients, maps, spaces
from plot_experiment_panels import concrete_figure, ratio_figure
from plot_error_maps import error_figure

HERE = Path(__file__).resolve().parent
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 8.8, 'axes.titlesize': 8.8,
         'axes.labelsize': 8.8, 'axes.linewidth': .55, 'xtick.labelsize': 8.2,
         'ytick.labelsize': 8.2, 'legend.fontsize': 8.5, 'pdf.fonttype': 42,
         'mathtext.fontset': 'dejavusans', 'figure.dpi': 150, 'svg.fonttype': 'none',
         'svg.hashsalt': 'mini-kan-ml-r58-experiment', 'savefig.facecolor': 'white'}


def render(output, name, fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text():
            continue
        assert text.get_fontsize() >= 8, (name, text.get_text())
        bounds = text.get_window_extent(renderer)
        assert fig.bbox.contains(bounds.x0, bounds.y0) and fig.bbox.contains(bounds.x1, bounds.y1), (name, text.get_text(), bounds)
    stamp = datetime(2020, 1, 1, tzinfo=timezone.utc)
    for ext, meta in [('pdf', {'CreationDate': stamp, 'ModDate': stamp}),
                      ('svg', {'Date': stamp.isoformat()})]:
        fig.savefig(output / f'{name}.{ext}', metadata=meta, dpi=300)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=HERE)
    args = cli.parse_args()
    data = coefficients(HERE)
    x1, x2, e = maps(HERE.parents[2])
    independent, common = spaces(HERE.parents[2])
    args.output.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE):
        figures = {'coefficients': ratio_figure(data), 'error_maps': error_figure(x1, x2, e),
                   'error_ratios': error_figure(x1, x2, e, relative=True),
                   'concrete_spaces': concrete_figure(independent, common)}
        for name, fig in figures.items():
            render(args.output, name, fig)
    r = np.log10(e[:, 1:] / e[:, :1])
    proof = {'coefficient_points': len(data), 'independent_cells': sum(map(len, independent)),
             'common': common, 'error_shape': list(e.shape), 'relative_shape': list(r.shape),
             'E_extrema': [float(e.min()), float(e.max())], 'R_extrema': [float(r.min()), float(r.max())],
             'E_outside_color_range': int(np.count_nonzero((e < 5e-7) | (e > 5e-2))),
             'R_outside_color_range': int(np.count_nonzero(np.abs(r) > 3.5)),
             'SHA256': {f'{n}.{ext}': hashlib.sha256((args.output/f'{n}.{ext}').read_bytes()).hexdigest()
                        for n in figures for ext in ('pdf', 'svg')}}
    (args.output / 'experiment_checks.json').write_text(json.dumps(proof, indent=2) + '\n')


if __name__ == '__main__':
    main()
