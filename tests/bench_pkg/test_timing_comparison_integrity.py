"""T-ML-12c comparisons require Holm step-down and all measured competitors."""
import math

import pytest
from scipy.stats import binomtest

from minimal_kan_bench.suites.timing_e import _t12c_analysis as A, _t12c_stats as S


@pytest.mark.parametrize('train_wins,inf_wins,expected', [
    (8, 8, ('difference not established', 'difference not established')),
    (9, 8, ('win', 'win')),
    (8, 9, ('win', 'win')),
    (1, 1, ('difference not established', 'difference not established')),
    (0, 1, ('loss', 'loss')),
])
def test_holm_only_advances_after_rejecting_first_hypothesis(monkeypatch, train_wins, inf_wins, expected):
    def rows(times, cells, fam, eps, which, block_times):
        w = train_wins if which == 1 else inf_wins
        return [{'r': 2., 'sign': 1}]*w + [{'r': .5, 'sign': -1}]*(9-w)

    monkeypatch.setattr(S, 'analyse', rows)
    result = A.hc_verdicts({}, {}, {}, 1e-5, {})
    for name, wins, want in zip(('HC-train', 'HC-inf'), (train_wins, inf_wins), expected):
        v = result[name]['verdict']
        assert v['p'] == pytest.approx(binomtest(wins, 9, .5).pvalue)
        assert v['outcome'] == want


@pytest.mark.parametrize('missing', ['fourier', 'cheb_vec'])
def test_fastest_rival_requires_every_reaching_method_and_implementation(missing):
    target, eps, P, d = 'c_example', 1e-5, 16, 1
    cells = {(target, m, eps): dict(node=P, dim=d) for m in ('phi_hat', 'cheb', 'fourier')}
    times = {('phi_hat', 'T', S.k_per_edge('phi_hat', P, d), d): (1., 1.),
             ('cheb_loop', None, S.k_per_edge('cheb', P, d), d): (2., 2.),
             ('cheb_vec', None, S.k_per_edge('cheb', P, d), d): (3., 3.),
             ('fourier', None, S.k_per_edge('fourier', P, d), d): (.5, .5)}
    full = S.analyse(times, cells, {}, eps, 1)[0]
    assert full['r'] == .5 and full['sign'] == -1
    incomplete = {k: v for k, v in times.items() if k[0] != missing}
    result = S.analyse(incomplete, cells, {}, eps, 1)[0]
    assert 'sign' not in result and 'rival timing missing' in result['note']


@pytest.mark.parametrize('bad', [0., -1., math.inf, math.nan])
def test_invalid_timing_is_not_a_valid_cost(bad):
    assert S.cost({('rbf', None, 16, 1): (1., bad)}, 'rbf', 16, 1) is None


def test_crossover_is_only_an_upper_bound_if_earlier_rival_timing_missing():
    times = {('phi_hat', 'T', 8, 1): (1., 1.), ('phi_hat', 'T', 16, 1): (1., 1.),
             ('rbf', None, 16, 1): (2., 2.)}
    plan = [dict(kind='curve', d_in=1, K=k) for k in (8, 16)]
    result = A.crossover_report(times, plan)['bases']['rbf']
    assert result['K_star'] == 16
    assert result['K_star_is_upper_bound']
    assert result['dropped_K_below'] == [8]
