"""Replay consolidated selected tensors and validation histories; no training."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'experiments/_support'))
from common import check_export, source_identity, wrapper_inputs, guard_wrapper_inputs, new_output, read, setup, write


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
    from minimal_kan_bench.suites.approx_e import _targets as targets
    from evaluate_batch import describe
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    config = read(HERE / 'config.json')
    ref = HERE / 'reference'
    original = read(ref / 'result.json')
    identities = read(ref / 'tensor-identities.json')
    states = torch.load(ref / 'selected-states.pt', weights_only=True, map_location='cpu')
    rows = original['rows']
    expected_cells = [(seed,target,v['id'],v['params']) for seed in config['init_seeds']
                      for target in config['targets'] for v in config['variants']]
    assert len(rows) == len(identities) == len(states) == config['expected_cells'] == 80
    assert set(states) == {str(i) for i in range(80)} and original['test_evaluations_at_seal'] == 0
    assert original['test_evaluations'] == 80 and original['complete'] is True
    with np.load(ref / 'arrays.npz', allow_pickle=False) as data, torch.no_grad():
        generator = torch.Generator().manual_seed(config['data_seed'])
        originals = {}
        for key,n in [('train',config['n_train']),('test',config['n_test']),('val',config['n_val'])]:
            points = torch.rand(n,2,generator=generator,dtype=torch.float64)
            originals[key] = points
            np.testing.assert_array_equal(points.numpy(),data[f'x_{key}_original'])
            array_key = 'x_test_reserved' if key == 'test' else f'x_{key}'
            np.testing.assert_array_equal((2*points-1).numpy(),data[array_key])
        for name in config['targets']:
            structure,matched = targets.META_MD[name]
            f = targets.ETarget(name,targets.SPECS_MD[name],norm=config['normalization'],structure=structure,matched=matched)
            for key in ('train','val','test'):
                np.testing.assert_array_equal(f(originals[key]).numpy(),data[f'{name}_y_{key}'])
        epochs = data['validation_epochs']
        assert epochs.tolist() == list(range(0,1200,25)) + [1199]
        assert data['validation_errors'].shape == (80,49)
        for i,(row,identity,expected) in enumerate(zip(rows,identities,expected_cells)):
            cell = row['cell']
            assert cell == {'index':i,'seed':expected[0],'target':expected[1],'variant':expected[2],'params':expected[3]}
            assert identity['cell_index'] == i and tensor_digest(states[str(i)]) == identity['state_dict_sha256']
            history = data['validation_errors'][i]
            assert bool(np.isfinite(history).all())
            j = int(np.argmin(history))
            assert int(epochs[j]) == row['selected_epoch']
            assert float(history[j]) == row['validation_rmse']
            assert bool(row['best_at_budget_edge']) == (int(epochs[j]) == config['epochs']-1)
            assert float(history[-1]) == row['same_step_validation_rmse']
            assert row['selected_utc'] <= original['sealed_utc'] <= row['test_started_utc'] <= row['test_completed_utc']
            assert row['test_evaluations'] == 1 and row['n_parameters'] == config['model_parameter_count']
            model = make_kan(cell['params'],config['widths'],config['n'],sigma_c=config['sigma_c'])
            model.load_state_dict(states[str(i)],strict=True)
            assert sum(p.numel() for p in model.parameters() if p.requires_grad) == row['n_parameters']
            val = model(torch.from_numpy(data['x_val'])).squeeze(-1).numpy()
            test = model(torch.from_numpy(data['x_test_reserved'])).squeeze(-1).numpy()
            vm = float(np.sqrt(np.mean((val-data[f'{cell["target"]}_y_val'])**2)))
            tm = float(np.sqrt(np.mean((test-data[f'{cell["target"]}_y_test'])**2)))
            linf = float(np.max(np.abs(test-data[f'{cell["target"]}_y_test'])))
            for actual,stored in [(vm,row['validation_rmse']),(tm,row['test_rmse']),(linf,row['test_linf'])]:
                assert math.isclose(actual,stored,rel_tol=1e-11,abs_tol=1e-13),(i,actual,stored)
        for group in original['groups']:
            subset = [r for r in rows if r['cell']['target']==group['target'] and r['cell']['variant']==group['variant']]
            assert len(subset)==10
            for key in ['test_rmse','test_linf','same_step_validation_rmse']:
                assert describe([r[key] for r in subset]) == group[key]
            assert [r['cell']['seed'] for r in subset if r['best_at_budget_edge']] == group['budget_edge_seeds']
    return {'verification':'PASS','cells':80,'groups':original['groups'],
            'budget_edge_cells':sum(r['best_at_budget_edge'] for r in rows),
            'note':'Checks all validation argmins and tensor identities; recalculates validation/test errors without stored predictions or retraining.'}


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
    report['reference_files_verified'] = count
    write(out / 'verification.json', report)
    print('PASS: replayed all 80 selected models, validation selections and eight groups')


if __name__ == '__main__':
    main()
