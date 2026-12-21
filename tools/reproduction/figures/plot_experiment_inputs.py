"""Read saved inputs for the paper figures (no fit or model evaluation)."""
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np

RATIOS = Path('coefficient-ratios.csv')
MAPS = Path('experiments/adaptive-multilayer/nonlinear-slsqp/reference/figure-5.npz')
CONCRETE = Path('experiments/real-data-regression/compact/reference/concrete_reserve_results.json')
HASHES = {
    CONCRETE: '568467c03aadb6e40ca406d68dfd3f4185ffe7a1f20d8d8877927f4fba9549f2',
    RATIOS: '0048b89dd2c36c541281991fbc9a6389a5742475276fc30cd49129476edd1718',
    MAPS: '170961bd29d578decd649cee14240792997187833afbbfb914654b556e8c39fc',
}


def checked(root, rel):
    data = (root / rel).read_bytes()
    if rel == RATIOS:
        data = data.replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != HASHES[rel]:
        raise ValueError(f'Checksum mismatch: {root / rel}')
    return data


def csv_rows(root, rel):
    return list(csv.DictReader(io.StringIO(checked(root, rel).decode())))


def coefficients(root):
    rows = csv_rows(root, RATIOS)
    series = {(r['target'], float(r['epsilon'])): float(r['ratio']) for r in rows}
    assert len(rows) == len(series) == 24 and all(np.isfinite(x) and x > 0 for x in series.values())
    for eps, wins, ties, ratio in ((1e-3, 8, 4, 1.18), (1e-5, 10, 2, 1.50)):
        subset = [r for r in rows if float(r['epsilon']) == eps]
        assert sum(r['outcome'] == 'W' for r in subset) == wins
        assert sum(r['outcome'] == 'T' for r in subset) == ties
        assert round(float(np.median([float(r['ratio']) for r in subset])), 2) == ratio
    return series


def maps(root):
    with np.load(io.BytesIO(checked(root, MAPS)), allow_pickle=False) as data:
        assert data['regimes'].tolist() == ['matched', 'detuned']
        assert data['modes'].tolist() == ['alternating_common_output', 'alternating_fixed_hidden',
                                         'alternating_all', 'frozen_output_budget']
        x1, x2 = data['x1'], data['x2']
        assert all(np.array_equal(x, np.linspace(-1, 1, 201)) for x in (x1, x2))
        e = data['median_absolute_error']
    assert e.shape == (2, 4, 201, 201) and np.isfinite(e).all() and (e > 0).all()
    return x1, x2, e


def spaces(root):
    archive = json.loads(checked(root, CONCRETE))
    assert archive['dataset'] == 'concrete' and len(archive['evaluated']) == 5
    independent, common = [], []
    for j, records in enumerate(archive['evaluated']):
        for arm in ('independent', 'common'):
            record, = [r for r in records if (r['arm'], r['n'], r['transform'], r['kind'])
                       == (arm, 3, 'raw', 'jump')]
            assert record['fold'] == j and record['stored'] == 40
            codes = [code.replace('EP', 'E') for code in record['spaces']]
            assert len(codes) == 8
            if arm == 'independent':
                independent.append(codes)
            else:
                assert codes == ['E-'] * 8
                common.append(codes[0])
    return independent, common
