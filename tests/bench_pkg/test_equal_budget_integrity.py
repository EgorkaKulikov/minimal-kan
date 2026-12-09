"""Parameter budgets and validation ranking must agree with the actual experiment."""
import math

import pytest
import torch

from minimal_kan_bench.suites.baselines_e import _jobs as J, _models as M
from minimal_kan_bench.suites.baselines_e import analysis as A


def row(P, cfg, seed, e2, e10, status='ok'):
    return dict(target='a1', P=P, method='B', cfg_id=cfg, seed=seed,
                rmse_val_2000=e2, rmse_val_10000=e10, status=status,
                diverged=False, s_per_epoch=.01)


def test_actual_parameter_count_must_match_budget_before_training(monkeypatch):
    job = dict(target='a1', method='B', cfg=M.grids()['B'][0], P=100,
               seed=1, epochs=[1], lr=.01, part='pilot')
    monkeypatch.setattr(M, 'build', lambda *args, **kw: torch.nn.Linear(1, 1))
    trained = []
    monkeypatch.setattr(J, '_train_state_at', lambda *args: trained.append(True) or {})
    with pytest.raises(ValueError, match='parameter count'):
        J.run_job(job, 11)
    assert not trained


@pytest.mark.parametrize('target', ['a1', 'comp2d_harm'])
@pytest.mark.parametrize('method', ['phi_hat', 'B', 'rbf', 'cheb', 'fourier', 'mlp'])
def test_internal_builders_match_analytic_budget(target, method):
    widths = M.ARCH[target]
    checked = 0
    for cfg in M.grids()[method]:
        matched = M.match_params(method, cfg, widths, 100, layernorm=True)
        if matched is None:
            continue
        size, count = matched
        if method == 'phi_hat' and M.lam_abs(cfg)*2/size > 2 + 1e-12:
            continue
        model = M.build(method, cfg, widths, size, layernorm=True)
        assert M.n_trainable(model) == count
        assert abs(count - 100) <= M.TOL*100
        checked += 1
    assert checked


def test_pilot_does_not_pool_different_parameter_budgets():
    rows = [row(100, 0, 1, 1., 1.), row(100, 1, 1, 2., 2.),
            row(200, 0, 1, 3., 3.), row(200, 1, 1, 1., 1.)]
    result = A.pilot_summary(rows, [])
    assert [(r['P'], r['cfg_2000'], r['cfg_10000']) for r in result['ranking']] == [(100, 0, 0), (200, 1, 1)]
    assert result['all_pass']
    text = A.tables({'pilot_summary': result}, {})['pilot-ranking.md']
    assert 'P=100' in text and 'P=200' in text


def test_pilot_cannot_rank_a_configuration_on_fewer_seeds():
    rows = [row(100, 0, 1, .01, .01), row(100, 1, 1, 1., 1.), row(100, 1, 2, 1., 1.)]
    result = A.pilot_summary(rows, [])
    assert result['ranking'][0]['cfg_2000'] == 1
    assert result['ranking'][0]['cfg_10000'] == 1
    assert not result['all_pass']


def test_pilot_with_missing_entire_configuration_cannot_pass():
    rows = [row(100, 0, 1, 1., 1.)]
    plan = {('a1', 100, 'B', cfg, 1) for cfg in (0, 1)}
    result = A.pilot_summary(rows, [], expected_jobs=plan)
    assert not result['all_pass']


def test_duplicate_seed_is_not_an_extra_observation():
    rows = [row(100, 0, 1, 1., 1.), row(100, 0, 1, 2., 2.)]
    with pytest.raises(ValueError, match='duplicate'):
        A.pilot_summary(rows, [])


def test_two_exact_fits_pass_the_ranking_check():
    result = A.pilot_summary([row(100, 0, 1, 0., 0.)], [])
    assert result['all_pass']
    assert result['ranking'][0]['ratio'] == 1.


@pytest.mark.parametrize('bad', [math.inf, math.nan, -1.])
def test_all_invalid_validation_errors_cannot_select_a_configuration(bad):
    result = A.pilot_summary([row(100, 0, 1, bad, bad)], [])
    assert not result['ranking']
    assert not result['all_pass']


def test_no_feasible_configuration_is_not_a_successful_pilot():
    result = A.pilot_summary([row(100, 0, 1, 1., 1., status='infeasible_P')], [])
    assert not result['all_pass']
