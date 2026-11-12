"""Platform-independent properties of the verdict statistics (run in CI; review v2 TS-2).

``test_stats_targets`` compares with golden fixtures and is ``reference_platform``. These hand-made cases
pin the decision rule itself: Holm step-down thresholds, the direction of win / loss, the tie rule of
the ratio sign test and the minimal number of wins.
"""
import math

import pytest

from minimal_kan_bench import stats as S


def test_holm_step_down_thresholds():
    # alpha / (m - rank): 0.01 <= 0.05/3, 0.02 <= 0.05/2, 0.03 <= 0.05 -> all rejected
    # (a Bonferroni threshold alpha / m would keep 0.02 and 0.03)
    assert S.holm([0.01, 0.02, 0.03]) == [True, True, True]
    assert S.holm([0.03, 0.01, 0.02]) == [True, True, True]        # order of the input is kept
    assert S.holm([0.01, 0.04, 0.03]) == [True, False, False]      # stops at the first non-rejection
    assert S.holm([0.2, 0.001]) == [False, True]
    assert S.holm([]) == []


@pytest.mark.parametrize("r,verdict", [([2.0] * 10, "win"), ([0.5] * 10, "loss"),
                                       ([1.0] * 10, "equivalence"),
                                       ([2.0, 0.5, 3.0, 0.4, 1.1], "difference not established")])
def test_outcome_direction(r, verdict):
    # r = E_rival / E_ours: r > 1 means ours is better -> win
    o = S.outcome(r)
    assert o["verdict"] == verdict


def test_outcome_win_needs_significance():
    assert S.outcome([2.0] * 5)["verdict"] != "win"                 # n = 5 cannot reach p < 0.05
    assert S.outcome([2.0] * 6)["verdict"] == "win"


def test_sign_test_ratios_drops_ties():
    assert S.sign_test_ratios([1.0, 1.0, 2.0, 0.5]) == (1, 1, 1.0)
    pos, neg, p = S.sign_test_ratios([1.0] * 3 + [2.0] * 6)
    assert (pos, neg) == (6, 0) and math.isclose(p, 2 / 64)
    assert S.sign_test_ratios([1.0, 1.0]) == (0, 0, 1.0)


def test_sign_test_and_min_wins():
    st = S.sign_test([1.0] * 6)
    assert st == {"pos": 6, "n": 6, "p": 2 / 64}
    assert S.sign_test([0.0, float("nan")])["n"] == 0
    assert [S.min_wins_sign_test(n) for n in (5, 6, 12)] == [None, 6, 10]


def test_prob_superiority_counts_ties_half():
    assert S.prob_superiority([2.0, 1.0, 0.5, 4.0]) == pytest.approx(2.5 / 4)
