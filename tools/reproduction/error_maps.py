"""Reconstruct the numerical panels of Figure 5 from saved models."""

import csv
import json
import sys
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


REGIMES = ('matched', 'detuned')
MODES = (
    'alternating_common_output', 'alternating_fixed_hidden',
    'alternating_all', 'frozen_output_budget',
)
TITLES = (
    'Common output', 'Polynomial input,\nindependent output',
    'All edges,\noutput pair reselected', 'All edges,\nfixed output pair',
)


def _experiment(directory):
    # The archived driver uses sibling imports, including one named coverage.
    siblings = ('coverage', 'tail_regularizer')
    previous = {name: sys.modules.pop(name) for name in siblings if name in sys.modules}
    sys.path.insert(0, str(directory))
    try:
        spec = spec_from_file_location('_mini_kan_v23_nonlinear', directory / 'run.py')
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)
        for name in siblings:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


def _key(row):
    return row['regime'], int(row['seed']), row['mode']


def _records(directory):
    reference = directory / 'reference'
    with (reference / 'results.csv').open(newline='', encoding='utf-8') as stream:
        rows = [r for r in csv.DictReader(stream)
                if r['rule'] == 'coverage' and r['kind'] == 'jump' and r['mode'] in MODES]
    with (reference / 'primary_selected.jsonl').open(encoding='utf-8') as stream:
        states = [json.loads(line) for line in stream]
    schedule = [(r, int(s)) for r, s in
                (line.split() for line in (directory / 'jobs.txt').read_text().splitlines())]
    expected = {(r, s, m) for r, s in schedule for m in MODES}
    by_state = {_key(s): s for s in states}
    by_result = {_key(r): r for r in rows}
    if len(expected) != 80 or len(rows) != 80 or len(states) != 80 or not (
        by_state.keys() == by_result.keys() == expected
    ):
        raise ValueError('Expected exactly one saved model and result per split and panel')
    return by_state, by_result


def export_error_maps(root: Path, out: Path) -> list[Path]:
    """Write the grid, a rendering, and an audit of all 80 grid evaluations."""
    # Avoid loading the scientific stack when exporting only tables.
    import numpy as np
    import torch
    from minimal_kan.basis import LocalHyp, LocalTrig, MinimalSplineBasis, Poly

    directory = root / 'experiments/adaptive-multilayer/nonlinear'
    states, records = _records(directory)
    experiment = _experiment(directory)
    constructors = {'B': lambda _: Poly(), 'T': LocalTrig, 'H': LocalHyp}
    axis = np.linspace(-1, 1, 201)
    points = np.stack(np.meshgrid(axis, axis, indexing='ij'), axis=-1).reshape(-1, 2)
    truth = {r: experiment.target(points, r) for r in REGIMES}
    panels = defaultdict(list)
    checked = []
    with torch.inference_mode():
        bases = [MinimalSplineBasis.uniform(experiment.N, -1., 1., constructors[f](v))
                 for f, v in experiment.SPECS]

        def dense(space, values):
            return bases[space].dense(torch.from_numpy(np.ascontiguousarray(values))).numpy()

        # Same forward calculation and grid as the independent coverage audit.
        inputs = [[dense(i, points[:, j]) for j in range(2)] for i in range(len(bases))]
        for key, state in sorted(states.items()):
            regime, seed, mode = key
            h = np.asarray(state['h']).reshape(2, 2, experiment.W)
            z = [sum(inputs[state['spaces'][2*q+j]][j] @ h[q, j] for j in range(2))
                 for q in range(2)]
            design = np.column_stack([dense(i, z[q]) for q, i in enumerate(state['pair'])])
            error = np.abs(design @ np.asarray(state['c']) - truth[regime])
            rmse, peak = float(np.sqrt(np.mean(error**2))), float(error.max())
            row = records[key]
            ref_rmse, ref_peak = float(row['grid_rmse']), float(row['grid_max_abs'])
            if not np.allclose([rmse, peak], [ref_rmse, ref_peak], rtol=0, atol=1e-11):
                raise ValueError(f'Archived grid errors disagree for {key}')
            checked.append((regime, seed, mode, rmse-ref_rmse, peak-ref_peak))
            panels[regime, mode].append(error)

    grids = np.stack([
        np.stack([np.median(panels[r, m], axis=0).reshape(201, 201) for m in MODES])
        for r in REGIMES
    ])
    out.mkdir(parents=True, exist_ok=True)
    data = out / 'figure-5.npz'
    plot = out / 'figure-5.png'
    audit = out / 'figure-5-grid-check.csv'
    np.savez_compressed(data, x1=axis, x2=axis, regimes=REGIMES, modes=MODES,
                        median_absolute_error=grids)
    _render(plot, grids)
    with audit.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['regime', 'seed', 'mode', 'grid_rmse_delta', 'grid_max_abs_delta'])
        writer.writerows(checked)
    return [data, plot, audit]


def _render(path, grids):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LogNorm
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.5, 5.5), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 4, sharex=True, sharey=True)
    # Match the range of the common logarithmic scale in Figure 5.
    norm = LogNorm(vmin=1e-6, vmax=1e-1, clip=True)
    for i, row in enumerate(axes):
        for j, ax in enumerate(row):
            # Arrays are indexed by (x1, x2); imshow rows are vertical (x2).
            image = ax.imshow(np.maximum(grids[i, j].T, norm.vmin), origin='lower',
                              extent=(-1, 1, -1, 1), interpolation='nearest',
                              cmap='viridis', norm=norm)
            if i == 0:
                ax.set_title(TITLES[j], fontsize=10)
            if i == 1:
                ax.set_xlabel(r'$x_1$')
            if j == 0:
                ax.set_ylabel(('Matched' if i == 0 else 'Detuned') + '\n' + r'$x_2$')
            ax.set(xticks=(-1, 0, 1), yticks=(-1, 0, 1))
    fig.colorbar(image, ax=axes, label='Median absolute error')
    fig.savefig(path, dpi=180)
