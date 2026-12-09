"""Nonfinite objectives cannot establish shape recovery or select a model."""
import math

import numpy as np
import pytest

from minimal_kan_bench.common import shape_search as S, stlsq as ST


@pytest.mark.parametrize('bad', [math.inf, -math.inf, math.nan, -1.])
def test_invalid_reference_criterion_cannot_certify_search(bad):
    result = S.quality(lambda th: bad, .1, [1.])
    assert not result['search_ok']
    assert 'crit_true_error' in result


def test_failed_reference_criterion_cannot_certify_search():
    def fail(th):
        raise ValueError('reference fit failed')

    result = S.quality(fail, .1, [1.])
    assert not result['search_ok']
    assert 'reference fit failed' in result['crit_true_error']


@pytest.mark.parametrize('bad', [math.inf, -math.inf, math.nan, -1.])
def test_invalid_estimated_criterion_cannot_certify_search(bad):
    assert not S.quality(lambda th: .2, bad, [1.])['search_ok']


def test_valid_reference_comparison_is_unchanged():
    assert S.quality(lambda th: .2, .1, [1.])['search_ok']
    assert not S.quality(lambda th: .2, .3, [1.])['search_ok']


@pytest.mark.parametrize('bad', [math.inf, math.nan, -1.])
def test_invalid_grid_objective_is_dropped_and_reported(bad):
    dropped = []

    def loss(th):
        return bad if th[0] < 1.5 else (th[0] - 3)**2

    with pytest.warns(RuntimeWarning, match='invalid value'):
        theta, value, _ = S.search(loss, 'TE', ([1., 2., 3., 4.],),
                                   lambda fam, th: True, dropped=dropped)
    assert theta[0] == pytest.approx(3., abs=1e-7)
    assert value < 1e-14
    assert dropped and all('invalid' in msg for _, msg in dropped)


@pytest.mark.parametrize('bad', [math.inf, math.nan, -1.])
def test_invalid_search_objectives_never_return_a_candidate(bad):
    with pytest.raises(RuntimeError, match='invalid'):
        S.search(lambda th: bad, 'TE', ([1., 2., 3.],), lambda fam, th: True)


def stlsq_problem():
    x = np.linspace(0, 1, 8)
    D = np.column_stack([np.ones_like(x), x])
    return D, 1 + x


@pytest.mark.parametrize('bad', [math.inf, math.nan, -1.])
def test_stlsq_rejects_entirely_invalid_validation_path(bad):
    D, y = stlsq_problem()
    with pytest.raises(RuntimeError, match='validation score'):
        ST.select(D, y, D, y, 2, lambda pred, ref: bad, ST.ALPHA)


def test_stlsq_excludes_negative_scores_from_candidate_selection():
    D, y = stlsq_problem()
    errors = iter([-1.] + [.1]*(ST.NTAU-1))
    _, _, score, _, info = ST.select(D, y, D, y, 2, lambda pred, ref: next(errors), ST.ALPHA)
    assert score == .1
    assert info['n_tau_ok'] == ST.NTAU-1
