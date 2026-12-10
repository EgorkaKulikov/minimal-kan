"""Replay the compact 81-fit reference; never fit new coefficients."""
from pathlib import Path
import argparse
import math
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'experiments/_support'))
from common import check_export, source_identity, wrapper_inputs, guard_wrapper_inputs, new_output, read, setup, write


def verify():
    import numpy as np
    import torch
    from minimal_kan_bench.suites.layers_e import _edges as edges
    from minimal_kan_bench.suites.layers_e._targets import make_targets
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    config = read(HERE / 'config.json')
    saved = read(HERE / 'reference/scan.json')
    scan = saved['rows']
    target = make_targets()['mix2']
    evaluation = {}
    with np.load(HERE / 'reference/arrays.npz', allow_pickle=False) as data, torch.no_grad():
        assert len(scan) == 81 and [r['index'] for r in scan] == list(range(81))
        assert data['coefficients'].shape == (81, 44)
        for kind, seed in zip(('fit', 'validation', 'test'), config['seeds']):
            points = torch.from_numpy(data[f'x_{kind}'])
            np.testing.assert_array_equal(points.numpy(), edges.sample(2, len(points), seed).numpy())
            np.testing.assert_array_equal(target(points).numpy(), data[f'y_{kind}'])
        replayed = []
        xval = torch.from_numpy(data['x_validation'])
        for i, row in enumerate(scan):
            assert row['candidate_indices'] == [i // 9, i % 9] and row['n_coefficients'] == 44
            assert row['specs'] == [config['candidates'][i // 9], config['candidates'][i % 9]]
            matrix, ok, cols = edges.design([tuple(s) for s in row['specs']], config['n'], xval)
            assert ok and cols == 44
            pred = (matrix @ torch.from_numpy(data['coefficients'][i])).numpy()
            error = float(np.linalg.norm(pred-data['y_validation']) / np.linalg.norm(data['y_validation']))
            assert math.isclose(error, row['validation_rel_l2'], rel_tol=1e-12, abs_tol=1e-27), (i,error,row['validation_rel_l2'])
            replayed.append(error)
        indices = {'independent': min(range(81), key=lambda i: replayed[i]),
                   'common': min(range(0,81,10), key=lambda i: replayed[i])}
        assert indices == saved['selected_indices'] and saved['test_generated_at_selection'] is False
        for name, i in indices.items():
            row = scan[i]
            matrix, ok, cols = edges.design([tuple(s) for s in row['specs']], config['n'], torch.from_numpy(data['x_test']))
            assert ok and cols == 44
            pred = (matrix @ torch.from_numpy(data['coefficients'][i])).numpy()
            error = float(np.linalg.norm(pred-data['y_test']) / np.linalg.norm(data['y_test']))
            result = saved['evaluation'][name]
            assert math.isclose(error, result['test_rel_l2'], rel_tol=1e-12, abs_tol=1e-27)
            assert result['selected_index'] == i and result['refit_after_selection'] is False
            evaluation[name] = result
    return {'verification':'PASS', 'candidate_count':81, 'common_count':9, 'evaluation':evaluation,
            'note':'Recomputes every validation prediction and both selected test errors from retained coefficients; no fit.'}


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
    report['reference_files_verified'] = count
    write(out / 'verification.json', report)
    print('PASS: replayed 81 coefficient vectors and both selected test errors')


if __name__ == '__main__':
    main()
