"""Export the Concrete results reported in the Mini-KAN paper."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from statistics import median

_ARCHIVE = Path('experiments/real-data-regression/compact/reference/concrete_reserve_results.json')
_ARMS = ('b2', 'common', 'independent', 'trig_common', 'trig_grid', 'trig_refined')
_FEATURES = (
    'Cement', 'Blast furnace slag', 'Fly ash', 'Water', 'Superplasticizer',
    'Coarse aggregate', 'Fine aggregate', 'Age',
)
_FOLDS = range(5)
_INTERVALS = (2, 3)
_PROTOCOLS = (('jump', 'raw'), ('jump', 'log_age'), ('ridge', 'raw'))


def _read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _reported_rows(root: Path, replay: Path | None) -> dict:
    if replay is None:
        source = root / _ARCHIVE
        archive = _read(source)
        if not isinstance(archive, dict) or archive.get('dataset') != 'concrete':
            raise ValueError(f'{source}: expected the Concrete archive')
        folds = archive.get('evaluated')
    else:
        source = replay
        files = [replay / f'concrete_{fold}.json' for fold in _FOLDS]
        if set(replay.glob('concrete_*.json')) != set(files):
            raise ValueError(f'{source}: expected concrete_0.json through concrete_4.json')
        folds = [_read(path) for path in files]

    if not isinstance(folds, list) or len(folds) != len(_FOLDS):
        raise ValueError(f'{source}: expected five Concrete folds')

    expected = {(n, kind, transform, arm) for n in _INTERVALS
                for kind, transform in _PROTOCOLS for arm in _ARMS}
    result = {}
    for fold, records in enumerate(folds):
        if not isinstance(records, list) or len(records) != len(expected):
            raise ValueError(f'{source}: fold {fold} must have {len(expected)} records')
        seen = set()
        for row in records:
            if not isinstance(row, dict) or row.get('dataset') != 'concrete' or row.get('fold') != fold:
                raise ValueError(f'{source}: invalid record in Concrete fold {fold}')
            n, kind, transform, arm = key = tuple(row.get(k) for k in ('n', 'kind', 'transform', 'arm'))
            if key not in expected or key in seen:
                raise ValueError(f'{source}: unexpected or duplicate record {key} in fold {fold}')
            seen.add(key)
            if (kind, transform) != ('jump', 'raw'):
                continue
            spaces = row.get('spaces')
            rmse = row.get('rmse')
            if (row.get('stored') != len(_FEATURES) * (n + 2)
                    or not isinstance(spaces, list) or len(spaces) != len(_FEATURES)
                    or not all(isinstance(s, str) and s for s in spaces)
                    or type(rmse) not in (int, float) or not isfinite(rmse) or rmse < 0):
                raise ValueError(f'{source}: invalid reported data for {key} in fold {fold}')
            result[fold, n, arm] = row
    return result


def export(root: Path, selection: str, concrete_replay: Path | None = None) -> dict[str, list[list]]:
    """Return the requested CSV rows, including the header, without fitting."""
    if selection not in ('table-7', 'figure-6'):
        raise ValueError(f'Unsupported Concrete result: {selection}')
    rows = _reported_rows(root, concrete_replay)
    if selection == 'table-7':
        table = [[
            'Intervals', 'Coefficients', 'B2-KAN', 'Mini-KAN (common)', 'Mini-KAN (independent)',
            'Trig (common)', 'Trig (independent)', 'Trig (refined)',
        ]]
        for n in _INTERVALS:
            scores = [f'{median(rows[f, n, arm]["rmse"] for f in _FOLDS):.4f}' for arm in _ARMS]
            table.append([n, rows[0, n, _ARMS[0]]['stored'], *scores])
        return {'table-7.csv': table}

    labels = {'EP-': 'E-', 'EP+': 'E+'}
    figure = [['Fold', *_FEATURES]]
    for fold in _FOLDS:
        if concrete_replay is None and rows[fold, 3, 'common']['spaces'] != ['EP-'] * len(_FEATURES):
            raise ValueError(f'Unexpected archived common space in Concrete fold {fold}')
        spaces = rows[fold, 3, 'independent']['spaces']
        figure.append([fold + 1, *(labels.get(s, s) for s in spaces)])
    return {'figure-6.csv': figure}
