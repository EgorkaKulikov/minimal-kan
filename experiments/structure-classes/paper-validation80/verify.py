"""Replay all 80 validation-selected models; no training or model selection on test."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'tools/paper_ml'))
from common import check_export, source_identity, wrapper_inputs, guard_wrapper_inputs, new_output, read, setup, sha, write


def tensor_digest(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name, str(a.dtype), list(a.shape)]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def replay():
    import numpy as np
    import torch
    from minimal_kan_bench.suites.approx_e._md_fit import make_kan
    from evaluate_batch import describe
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    config = read(HERE / 'config.json')
    ref = HERE / 'reference'
    data = np.load(ref / 'points-before-training.npz')
    from minimal_kan_bench.suites.approx_e import _targets as targets
    generator = torch.Generator().manual_seed(config['data_seed'])
    originals = {}
    for key, n in [('train', config['n_train']), ('test', config['n_test']), ('val', config['n_val'])]:
        originals[key] = torch.rand(n, 2, generator=generator, dtype=torch.float64)
        np.testing.assert_array_equal(originals[key].numpy(), data[f'x_{key}_original'])
    for name in config['targets']:
        structure, matched = targets.META_MD[name]
        f = targets.ETarget(name, targets.SPECS_MD[name], norm='e56', structure=structure, matched=matched)
        saved = np.load(ref / f'targets-before-training-{name}.npz')
        np.testing.assert_array_equal(f(originals['train']).numpy(), saved['y_train'])
        np.testing.assert_array_equal(f(originals['val']).numpy(), saved['y_val'])
        np.testing.assert_array_equal(f(originals['test']).numpy(), np.load(ref / f'test-target-{name}.npz')['y_test'])
    manifest = {r['path']: r for r in read(HERE / 'export-manifest.json')['files']}
    seal = read(ref / 'all-selected-before-test.json')
    original_result = read(ref / 'result.json')
    assert len(seal['cells']) == 80 and seal['test_evaluations_so_far'] == 0
    rows = []
    for selected in seal['cells']:
        cell = selected['cell']
        folder = ref / selected['directory']
        checkpoint = folder / 'selected-state.pt'
        metadata = manifest[str(checkpoint.relative_to(HERE))]
        assert metadata['original_sha256'] == selected['checkpoint_sha256']
        assert sha(folder / 'selection-before-test.json') == selected['selection_manifest_sha256']
        history = read(folder / 'validation-history.json')
        best = min(history, key=lambda x: x['validation_rmse'])
        assert len(history) == 49 and best['epoch'] == selected['selected_epoch']
        assert best['validation_rmse'] == selected['validation_rmse']
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        assert state['config_reference'] == 'config.json'
        assert state['cell'] == cell and state['selected_epoch'] == best['epoch']
        assert tensor_digest(state['state_dict']) == metadata['tensor_sha256']
        model = make_kan(cell['params'], config['widths'], config['n'], sigma_c=config['sigma_c'])
        model.load_state_dict(state['state_dict'], strict=True)
        yval = np.load(ref / f'targets-before-training-{cell["target"]}.npz')['y_val']
        ytest = np.load(ref / f'test-target-{cell["target"]}.npz')['y_test']
        with torch.no_grad():
            v = model(torch.from_numpy(data['x_val'])).squeeze(-1).numpy()
            t = model(torch.from_numpy(data['x_test_reserved'])).squeeze(-1).numpy()
        vm = float(np.sqrt(np.mean((v-yval)**2)))
        assert math.isclose(vm, best['validation_rmse'], rel_tol=1e-11, abs_tol=1e-13)
        saved = np.load(folder / 'test-once.npz')
        np.testing.assert_allclose(t, saved['prediction'], rtol=1e-11, atol=1e-13)
        result = read(folder / 'result.json')
        assert result['checkpoint_sha256'] == metadata['original_sha256']
        tm = float(np.sqrt(np.mean((t-ytest)**2)))
        assert math.isclose(tm, result['test_rmse'], rel_tol=1e-11, abs_tol=1e-13)
        assert result['test_started_utc'] >= seal['sealed_utc']
        rows.append(result)
    for group in original_result['groups']:
        values = [r['test_rmse'] for r in rows if r['cell']['target'] == group['target'] and r['cell']['variant'] == group['variant']]
        assert len(values) == 10
        assert describe(values) == group['test_rmse']
    return {'verification': 'PASS', 'cells': 80, 'groups': original_result['groups'],
            'budget_edge_cells': sum(r['best_at_budget_edge'] for r in rows),
            'note': 'Replay verifies saved validation and test predictions; no model is reselected.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    root = setup(HERE)
    runtime_source = source_identity(HERE)
    frozen_wrapper = wrapper_inputs(HERE)
    count = check_export(HERE)
    out = new_output(a.output, root)
    report = replay()
    if source_identity(HERE) != runtime_source:
        raise RuntimeError('Numerical sources changed during replay')
    guard_wrapper_inputs(HERE, frozen_wrapper)
    report['runtime_source_identity'] = runtime_source
    report['exported_files_verified'] = count
    write(out / 'verification.json', report)
    print('PASS: replayed 80 models and eight groups')


if __name__ == '__main__':
    main()
