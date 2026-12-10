"""Reconstruct the single-layer experiment results in the Mini-KAN v23 paper."""

from __future__ import annotations

import csv
import json
import math
import runpy
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

COEFFICIENTS = Path('experiments/param-efficiency/paper-unified-analysis')
SCAN = Path('experiments/heterogeneous-edges/paper-n20-validation/reference/scan.json')
THERMAL = Path('experiments/section7-controls/confirmatory_results.csv')
TOLERANCES = (1e-3, 1e-5)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _quadratic_summary(rows: list[dict]) -> dict[float, dict]:
    quadratic = [r for r in rows if r['method'] == 'B']
    by_tolerance = {r['eps']: r for r in quadratic}
    if len(quadratic) != 2 or set(by_tolerance) != set(TOLERANCES):
        raise ValueError('Expected one quadratic summary per paper tolerance')
    return by_tolerance


def _table_two(summary: dict[float, dict]) -> list[list]:
    rows = [['Polynomial edges', 'Tolerance', 'Mini-KAN wins', 'Mini-KAN losses',
             'Ties', 'Median coefficient ratio']]
    for eps in TOLERANCES:
        row = summary[eps]
        if row['median_status'] != 'exact' or row['median_lower'] != row['median_upper']:
            raise ValueError(f'The quadratic median ratio at tolerance {eps:g} is not exact')
        rows.append(['Quadratic', f'{eps:g}', row['W'], row['L'], row['T'], f"{row['median_lower']:.2f}"])
    return rows


def _space_name(spec: list) -> str:
    family, *parameters = spec
    return family + ','.join(f'{parameter:g}' for parameter in parameters)


def _table_three(root: Path) -> list[list]:
    selected = _read_json(root / SCAN)['evaluation']
    rows = [['Selection', 'First edge', 'Second edge', 'Relative test L2 error']]
    for mode in ('common', 'independent'):
        record = selected[mode]
        first, second = map(_space_name, record['specs'])
        rows.append([mode.title(), first, second, f"{record['test_rel_l2']:.2e}"])
    return rows


def _table_four(root: Path) -> list[list]:
    scales = {'equal_variance': 'Equal variance', 'original': 'Original scale'}
    couplings = (0.5, 1.0, 2.0)
    models = {
        'B2': 'B2-KAN', 'MS_common': 'Mini-KAN common',
        'MS_independent': 'Mini-KAN independent', 'Tri81': 'Tri-KAN 81',
        'Tri297': 'Tri-KAN 297', 'Tri_refined': 'Tri-KAN extended',
    }
    cells = defaultdict(dict)
    with (root / THERMAL).open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            if row['mode'] not in models:
                continue
            key = row['scale'], float(row['k']), row['mode']
            seed = int(row['seed'])
            rmse = float(row['test_rmse'])
            if seed in cells[key] or not math.isfinite(rmse) or rmse < 0:
                raise ValueError(f'Invalid confirmatory record for {key}, seed {seed}')
            cells[key][seed] = 1000 * rmse
    expected = {(scale, k, model) for scale in scales for k in couplings for model in models}
    if set(cells) != expected or any(len(cell) != 10 for cell in cells.values()):
        raise ValueError('Expected ten confirmatory splits for each scale, coupling and model')
    rows = [['Scale', 'Coupling k', 'Statistic (RMSE in 1e-3)', *models.values()]]
    for scale, label in scales.items():
        for k in couplings:
            block = [cells[scale, k, model] for model in models]
            if any(set(cell) != set(block[0]) for cell in block[1:]):
                raise ValueError(f'Confirmatory splits do not match at {scale}, k={k:g}')
            values = [list(cell.values()) for cell in block]
            rows.append([label, f'{k:g}', 'Median', *(f'{median(v):.3f}' for v in values)])
            quartiles = [quantiles(v, n=4, method='inclusive')[::2] for v in values]
            rows.append([label, f'{k:g}', 'Q1 and Q3', *(f'[{a:.3f}; {b:.3f}]' for a, b in quartiles)])
    return rows


def _figure_four(root: Path, accepted: dict[float, dict]) -> list[list]:
    # The historic command also enforces exact source provenance. Here we reuse
    # its analysis functions on the checkout's raw curves, without fitting.
    package = root / COEFFICIENTS
    config = _read_json(package / 'config.json')
    sys.path.insert(0, str(package))
    try:
        protocol = runpy.run_path(str(package / 'protocol.py'))
    finally:
        sys.path.pop(0)
    with (root / config['raw']).open(encoding='utf-8') as source:
        raw = [json.loads(line) for line in source if line.strip()]
    result = protocol['analyse'](raw, protocol['load_pe'](root))
    for eps, row in _quadratic_summary(result['summary']).items():
        reference = accepted[eps]
        if (any(row[key] != reference[key] for key in ('W', 'L', 'T', 'X', 'median_status'))
                or not math.isclose(row['median_lower'], reference['median_lower'], rel_tol=1e-10)):
            raise ValueError(f'Recomputed quadratic summary disagrees with the archive at {eps:g}')
    rows = [['Target', 'Tolerance', 'Quadratic / Mini-KAN coefficient ratio', 'Comparison']]
    targets = [f'c_{panel}_{band}' for panel in ('hk', 'hp', 'dk', 'dp') for band in ('low', 'mid', 'high')]
    outcomes = {'W': 'Win', 'L': 'Loss', 'T': 'Tie'}
    pairs = [result['pairs'][f'B|{eps:g}'] for eps in TOLERANCES]
    if any(set(group) != set(targets) for group in pairs):
        raise ValueError('Expected all twelve targets for each Figure 4 tolerance')
    for target in targets:
        for eps, group in zip(TOLERANCES, pairs):
            pair = group[target]
            ratio = pair['lower']
            if ratio is None or not math.isfinite(ratio) or ratio != pair['upper']:
                raise ValueError(f'Expected an uncensored ratio for {target}, tolerance {eps:g}')
            rows.append([target, f'{eps:g}', ratio, outcomes[pair['outcome']]])
    return rows


def export(root: Path, selection: str) -> dict[str, list[list]]:
    """Return the header and data rows of the requested manuscript CSV."""
    if selection in ('table-2', 'figure-4'):
        accepted = _read_json(root / COEFFICIENTS / 'reference/accepted-summary.json')
        summary = _quadratic_summary(accepted['summary'])
        rows = _table_two(summary) if selection == 'table-2' else _figure_four(root, summary)
    elif selection == 'table-3':
        rows = _table_three(root)
    elif selection == 'table-4':
        rows = _table_four(root)
    else:
        raise ValueError(f'Unknown single-layer experiment selection: {selection}')
    return {f'{selection}.csv': rows}
