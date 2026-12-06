"""Verify all 81 stored fits and replay selected predictions; never refit."""
from pathlib import Path
import argparse
import math
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'tools/paper_ml'))
from common import check_export, source_identity, wrapper_inputs, guard_wrapper_inputs, new_output, read, setup, write


def verify():
    import numpy as np
    import torch
    from minimal_kan_bench.suites.layers_e import _edges as edges
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ref = HERE / 'reference'
    scan = read(ref / 'validation-scan.json')['rows']
    data = np.load(ref / 'fit-validation.npz')
    assert len(scan) == 81 and [r['index'] for r in scan] == list(range(81))
    for i, row in enumerate(scan):
        saved = np.load(ref / f'candidate-{i:02d}.npz')
        assert row['candidate_indices'] == [i // 9, i % 9]
        assert row['n_coefficients'] == 44
        np.testing.assert_array_equal(saved['coefficients'], row['coefficients'])
        error = float(np.linalg.norm(saved['validation_predictions'] - data['y_validation']) / np.linalg.norm(data['y_validation']))
        assert math.isclose(error, row['validation_rel_l2'], rel_tol=1e-12, abs_tol=1e-27)
    expected = {'independent': min(scan, key=lambda x: x['validation_rel_l2']),
                'common': min((r for r in scan if r['candidate_indices'][0] == r['candidate_indices'][1]), key=lambda x: x['validation_rel_l2'])}
    winners = read(ref / 'selected-before-test.json')['winners']
    result = read(ref / 'result.json')
    test = np.load(ref / 'test-raw.npz')
    evaluation = {}
    with torch.no_grad():
        for name, row in expected.items():
            assert row == winners[name]
            mat, ok, cols = edges.design([tuple(s) for s in row['specs']], 20, torch.from_numpy(test['x_test']))
            assert ok and cols == 44
            pred = (mat @ torch.tensor(row['coefficients'])).numpy()
            np.testing.assert_allclose(pred, test[f'prediction_{name}'], atol=1e-13, rtol=1e-12)
            error = float(np.linalg.norm(test[f'prediction_{name}'] - test['y_test']) / np.linalg.norm(test['y_test']))
            assert math.isclose(error, result['evaluation'][name]['test_rel_l2'], rel_tol=1e-12, abs_tol=1e-27)
            evaluation[name] = result['evaluation'][name]
    return {'verification': 'PASS', 'candidate_count': 81, 'common_count': 9, 'evaluation': evaluation,
            'note': 'Checks saved outputs and replays predictions, without solving new least-squares problems.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    root = setup(HERE)
    runtime_source = source_identity(HERE)
    frozen_wrapper = wrapper_inputs(HERE)
    count = check_export(HERE)
    out = new_output(a.output, root)
    report = verify()
    if source_identity(HERE) != runtime_source:
        raise RuntimeError('Numerical sources changed during replay')
    guard_wrapper_inputs(HERE, frozen_wrapper)
    report['runtime_source_identity'] = runtime_source
    report['exported_files_verified'] = count
    write(out / 'verification.json', report)
    print(report)


if __name__ == '__main__':
    main()
