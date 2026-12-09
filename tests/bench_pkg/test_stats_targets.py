"""stats and targets of minimal_kan_bench agree with the former copies exactly.

The former side (experiments/paper-ml/common gk_harness / gk_targets and grant_bench.stats) is a golden
fixture (tests/bench_pkg/data/golden/stats_targets.*) produced with exactly these samples and inputs.
"""
import math

import pytest
import torch

from minimal_kan_bench import stats as S
from minimal_kan_bench.targets import get_target

from ._golden import load, nan_eq

A, V = load("stats_targets")
SAMPLES = [[float(x) for x in s] for s in V["samples"]]


@pytest.mark.parametrize("i", range(len(SAMPLES)))
def test_gk_harness_functions_identical(i):
    r, g = SAMPLES[i], V[f"gk/{i}"]
    logs = [math.log(x) for x in r if x > 0]
    assert nan_eq(S.sign_test(logs), g["sign_test"])
    assert nan_eq(S.median_ci_sign(r), g["median_ci_sign"])
    assert nan_eq(S.prob_superiority(r), g["prob_superiority"]) or g["prob_superiority"] == "nan"
    o = S.outcome(r)
    # Preserve the historical fixture, but do not pin its false-equivalence bug.
    # The singleton in sample 1 has zero coverage, not the required 95%.
    expected = "difference not established" if i == 1 else g["outcome"]["verdict"]
    assert o["verdict"] == expected
    assert nan_eq(o["sign"], g["outcome"]["sign"]) or g["outcome"]["sign"]["p"] == "nan"


@pytest.mark.parametrize("n", range(0, 30))
def test_min_wins_identical(n):
    assert S.min_wins_sign_test(n) == V["min_wins"][n]


@pytest.mark.parametrize("i", [i for i, s in enumerate(SAMPLES) if all(math.isfinite(x) for x in s)])
def test_grant_bench_functions_identical(i):
    r, g = SAMPLES[i], V[f"gs/{i}"]
    assert nan_eq(S.sign_test_ratios(r), g["sign_test"])
    assert nan_eq(S.median_ci_sign_tuple(r), g["median_ci_sign"])


def test_holm_identical():
    for case in V["holm"]:
        assert nan_eq(S.holm(case["p"]), case["holm"])


@pytest.mark.parametrize("name", ["f_T", "f_Tdelta", "f_H", "f_EP", "f_ET", "runge", "mixed",
                                  "sep2d_harm", "comp2d_et", "add2d_tet", "f_T+0.05", "f_T-0.10"])
def test_targets_identical(name):
    a, b = get_target(name), V[f"target/{name}"]
    assert a.d == b["d"] and a.scale == b["scale"] and a.formula == b["formula"]
    x = torch.rand(64, a.d, dtype=torch.float64, generator=torch.Generator().manual_seed(1)) * 2 - 1
    assert torch.equal(a(x), A[f"target/{name}/value"]) and torch.equal(a.grad(x), A[f"target/{name}/grad"])
