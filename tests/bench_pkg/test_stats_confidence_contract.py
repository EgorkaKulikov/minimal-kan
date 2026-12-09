"""Independent order-statistic and binomial checks of the outcome rule."""
import math

import pytest
from scipy.stats import binom, binomtest

from minimal_kan_bench import stats as S
from minimal_kan_bench.analysis import analyse_records


@pytest.mark.parametrize('n', [1, 2, 3, 4, 5])
def test_insufficient_confidence_cannot_establish_equivalence(n):
    o = S.outcome([1.] * n)
    assert o['median_ci']['coverage'] == pytest.approx(1 - 2 / 2**n)
    assert o['verdict'] == 'difference not established'


def test_sufficient_confidence_can_establish_equivalence():
    o = S.outcome([.9, .95, 1., 1., 1.05, 1.1])
    assert o['median_ci']['coverage'] >= .95
    assert o['verdict'] == 'equivalence'


@pytest.mark.parametrize('exact', [math.inf, 0.])
def test_exact_fit_ratios_are_kept_in_confidence_interval(exact):
    o = S.outcome([1.] * 6 + [exact] * 4)
    assert o['sign']['p'] == pytest.approx(.125)
    assert o['median_ci']['n'] == 10
    assert o['median_ci']['hi' if exact == math.inf else 'lo'] == exact
    assert o['verdict'] == 'difference not established'


def test_invalid_ratios_are_filtered_consistently():
    o = S.outcome([1.] * 6 + [-1., math.nan])
    assert o['median_ci']['n'] == 6
    assert o['verdict'] == 'equivalence'
    assert o['prob_superiority'] == .5


@pytest.mark.parametrize('n,k', [(1100, 540), (1200, 520)])
def test_large_sign_test_matches_scipy(n, k):
    r = S.sign_test([1.] * k + [-1.] * (n-k))
    assert r['p'] == pytest.approx(binomtest(k, n, .5).pvalue, rel=1e-12)


def test_large_median_interval_matches_binomial_coverage():
    n = 1100
    ci = S.median_ci_sign(list(range(n)))
    j = ci['lo']
    assert ci['hi'] == n-1-j
    assert ci['coverage'] == pytest.approx(1 - 2*binom.cdf(j, n, .5), abs=1e-12)
    assert ci['coverage'] >= .95
    assert 1 - 2*binom.cdf(j+1, n, .5) < .95


def test_one_cell_analysis_does_not_claim_equivalence():
    records = [{'status': 'ok', 'method': m, 'target': 'one', 'metrics': {'e': 1.}}
               for m in ('ours', 'rival')]
    result = analyse_records(records, {'metric': 'e', 'ours': 'ours'})
    assert result['comparisons']['rival']['verdict'] == 'difference not established'
