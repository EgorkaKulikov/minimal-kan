"""Failure accounting, seed pairing and state preservation for T-ML-13."""
import math

import numpy as np
import pytest
import torch

from minimal_kan_bench.suites.continual_e import _core as T, _select as S, _t13analysis as A


@pytest.mark.parametrize('fn', [S.select_buffer, S.select_lambda])
@pytest.mark.parametrize('invalid', [math.nan, math.inf])
def test_no_hyperparameter_selected_when_every_candidate_fails(fn, invalid, monkeypatch):
    monkeypatch.setattr(S, '_median_crit', lambda *args, **kw: (invalid, True))
    with pytest.raises(RuntimeError, match='finite validation'):
        fn('B', {}, {}, .01)


@pytest.mark.parametrize('fn,key', [(S.select_buffer, 'B'), (S.select_lambda, 'lam')])
def test_nan_candidate_does_not_beat_valid_log_error(fn, key, monkeypatch):
    grid = T.BUFFER_GRID if key == 'B' else T.LAMBDA_GRID
    it = iter([math.nan, -3.] + [-2.]*(len(grid)-2))
    monkeypatch.setattr(S, '_median_crit', lambda *args, **kw: (next(it), False))
    assert fn('B', {}, {}, .01)[key] == grid[1]


def test_all_invalid_space_candidates_are_diagnosed(monkeypatch):
    monkeypatch.setattr(S, '_admissible', lambda *args: True)
    monkeypatch.setattr(S, '_median_crit', lambda *args: (math.inf, True))
    with pytest.raises(RuntimeError, match='finite validation'):
        S.select_space('B', {}, .01)


def run(error, diverged=False):
    R = [[error]*4 for _ in range(4)]
    return {'R': R, 'm': A.metrics(R), 'diverged': diverged}


def test_diverged_run_is_not_ranked_by_its_restored_finite_error():
    rs = {1: run(1e-6, True)}
    assert A.cell_stat(rs, 'ACC_log') == math.inf
    assert not A.is_verification({1: run(1e-14, True)})


def test_both_failed_methods_are_not_a_tie_or_a_win():
    M = {('phi_hat','naive'): {1: run(.01, True)}, ('B','naive'): {1: run(.1, True)}}
    assert A.delta(M, ('B','naive'), {1}) is None


def test_comparison_needs_same_complete_seed_set():
    M = {('phi_hat','naive'): {1: run(.01), 2: run(1.)}, ('B','naive'): {1: run(.1)}}
    assert A.delta(M, ('B','naive'), {1,2}) is None
    assert A.delta(M, ('B','naive'), {1}) == pytest.approx(1.)


def test_best_of_eight_requires_all_eight_and_all_requested_seeds():
    M = {mv: {1: run(.1), 2: run(.1)} for mv in A.REMEDY}
    assert A.best_remedy(M, {1,2}) == A.REMEDY[0]
    M.pop(A.REMEDY[-1])
    assert A.best_remedy(M, {1,2}) is None


def test_all_failed_remedies_have_no_best_candidate():
    M = {mv: {1: run(math.inf, True)} for mv in A.REMEDY}
    assert A.best_remedy(M, {1}) is None


def test_invalid_error_matrix_cannot_be_a_verified_run():
    R = [[-1.]*4 for _ in range(4)]
    records = {'rows': [dict(stage='main', method='B', variant='naive', seed=1, R=R)]}
    rs = A.runs(records, 'main')[('B','naive')]
    assert A.cell_stat(rs, 'ACC_log') == math.inf
    assert not A.is_verification(rs)


def test_validation_criterion_rejects_invalid_errors():
    seq = {'Rval': np.array([[-1., 1.], [1., -1.]])}
    assert T.val_criterion(seq) == math.inf


def test_column_predictions_do_not_broadcast_in_training_or_rmse():
    m = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        m.weight.fill_(1.)
    x = np.arange(1., 4.)[:, None]
    y = x[:, 0]
    assert T.rmse(m, x, y) == 0
    rec = T.train_task(m, x, y, .01, steps=2)
    assert rec['loss0'] == 0.
    assert m.weight.item() == 1.


def test_selection_never_reads_test_data_and_keeps_one_model(monkeypatch):
    data = (np.ones((3,1)), np.ones(3))
    class NoTest:
        fit = val = data
        @property
        def test(self):
            raise AssertionError('test leakage')
    seen = []
    def step(model, *args, **kw):
        seen.append(model)
        with torch.no_grad():
            model.weight.add_(1.)
        return {'diverged': False}
    monkeypatch.setattr(T, 'train_task', step)
    m = torch.nn.Linear(1,1,bias=False,dtype=torch.float64)
    with torch.no_grad():
        m.weight.zero_()
    seq = T.run_sequence(lambda: m, [NoTest(), NoTest()], .01, n_tasks=2, need_test=False)
    assert seen == [m,m]
    assert m.weight.item() == 2.
    assert np.isnan(seq['R']).all()


def test_forgetting_metrics_match_independent_calculation():
    R = np.array([[1.,4.,8.],[2.,2.,8.],[4.,1.,2.]])
    want = dict(ACC=7/3, ACC_log=math.log10(8)/3,
                BWT_log=(math.log10(4)+math.log10(.5))/2, F=2.25)
    assert T.metrics(R) == pytest.approx(want)
    assert A.metrics(R.tolist()) == pytest.approx(want)
