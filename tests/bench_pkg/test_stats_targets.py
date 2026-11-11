"""stats and targets of minimal_kan_bench agree with the former copies exactly."""
import math
import random

import pytest
import torch

from minimal_kan.bench.grant_bench import stats as GS
from minimal_kan_bench import stats as S
from minimal_kan_bench.targets import get_target

from ._legacy import load

G = load("gk_harness")
GT = load("gk_targets")

rng = random.Random(7)
SAMPLES = [[math.exp(rng.gauss(0, 0.6)) for _ in range(n)] for n in (0, 1, 3, 5, 6, 9, 12, 20, 40)]
SAMPLES += [[1.0, 1.0, 2.0, 0.5], [3.0] * 12, [0.5] * 6 + [2.0] * 6, [1.1, float("nan"), 0.9, 2.0]]


@pytest.mark.parametrize("r", SAMPLES)
def test_gk_harness_functions_identical(r):
    logs = [math.log(x) for x in r if x > 0]
    assert S.sign_test(logs) == G.sign_test(logs) or (math.isnan(S.sign_test(logs)["p"])
                                                       and math.isnan(G.sign_test(logs)["p"]))
    a, b = S.median_ci_sign(r), G.median_ci_sign(r)
    assert set(a) == set(b) and all(a[k] == b[k] or (a[k] != a[k] and b[k] != b[k]) for k in a)
    assert S.prob_superiority(r) == G.prob_superiority(r) or math.isnan(G.prob_superiority(r))
    o_new, o_old = S.outcome(r), G.outcome(r)
    assert o_new["verdict"] == o_old["verdict"]
    assert o_new["sign"] == o_old["sign"] or math.isnan(o_old["sign"]["p"])


@pytest.mark.parametrize("n", range(0, 30))
def test_min_wins_identical(n):
    assert S.min_wins_sign_test(n) == G.min_wins_sign_test(n)


@pytest.mark.parametrize("r", [s for s in SAMPLES if all(math.isfinite(x) for x in s)])
def test_grant_bench_functions_identical(r):
    assert S.sign_test_ratios(r) == GS.sign_test(r)
    assert S.median_ci_sign_tuple(r) == GS.median_ci_sign(r)


def test_holm_identical():
    for _ in range(50):
        p = [rng.random() * 0.1 for _ in range(rng.randint(1, 8))]
        assert S.holm(p) == GS.holm(p)


@pytest.mark.parametrize("name", ["f_T", "f_Tdelta", "f_H", "f_EP", "f_ET", "runge", "mixed",
                                  "sep2d_harm", "comp2d_et", "add2d_tet", "f_T+0.05", "f_T-0.10"])
def test_targets_identical(name):
    a, b = get_target(name), GT.get_target(name)
    assert a.d == b.d and a.scale == b.scale and a.formula == b.formula
    x = torch.rand(64, a.d, dtype=torch.float64, generator=torch.Generator().manual_seed(1)) * 2 - 1
    assert torch.equal(a(x), b(x)) and torch.equal(a.grad(x), b.grad(x))
