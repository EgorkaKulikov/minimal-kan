"""Platform-independent properties of the targets, statistics and the training loop (run in CI).

The bit-exact comparison with the former harness code lives in the golden-fixture tests (``test_stats_targets``,
``test_training``, ``test_*_ceiling`` target checks); they are marked ``reference_platform``.  Here: the
normalisation of every target family, analytic gradients against autograd, the statistics on hand-checked
cases, and the training loop (convergence, stop rule, determinism for one seed in one process).
"""
import math

import pytest
import torch

from minimal_kan_bench import stats as S
from minimal_kan_bench.registry import get
from minimal_kan_bench.suites.synthetic_tml import model_for
from minimal_kan_bench.targets import get_target
from minimal_kan_bench.tasks.regression import make_data
from minimal_kan_bench.training import train

DT = torch.float64


@pytest.mark.parametrize("name", ["f_T", "f_H", "f_EP", "f_ET", "runge", "mixed", "sep2d_harm", "comp2d_et",
                                  "add2d_tet", "f_T-0.10"])
def test_core_targets_normalised_and_gradient(name):
    t = get_target(name)
    if t.d == 1:
        x = torch.linspace(-1.0, 1.0, 200001, dtype=DT)[:, None]
    else:
        g = torch.linspace(-1.0, 1.0, 801, dtype=DT)
        x = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    assert abs(float(t(x).abs().max()) - 1.0) < 1e-12
    xs = torch.rand(32, t.d, dtype=DT, generator=torch.Generator().manual_seed(1)) * 2 - 1
    xa = xs.clone().requires_grad_(True)
    (ga,) = torch.autograd.grad(t(xa).sum(), xa)
    assert torch.allclose(t.grad(xs), ga, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("prefix,names,probe", [
    ("e", ("poly1d", "harm1d", "exp1d", "mixed1d"), lambda d: torch.linspace(0.0, 1.0, 20001, dtype=DT)[:, None]),
    ("e347", ("poly1d", "harm1d", "exp1d", "mixed1d"), lambda d: torch.linspace(0.0, 1.0, 201, dtype=DT)[:, None]),
])
def test_experiment_targets_normalised_and_edge(prefix, names, probe):
    for nm in names:
        t = get("target", f"{prefix}:{nm}")
        assert abs(float(t(probe(1)).abs().max()) - 1.0) < 1e-12, nm
        u = torch.linspace(-1.0, 1.0, 11, dtype=DT)
        assert torch.allclose(t.edge(u), t(((u + 1.0) / 2.0)[:, None]), rtol=0, atol=1e-15), nm


def test_statistics_hand_checked():
    assert S.sign_test([1, 1, 1, -1]) == {"pos": 3, "n": 4, "p": 0.625}
    assert S.min_wins_sign_test(12) == 10 and S.min_wins_sign_test(6) == 6 and S.min_wins_sign_test(5) is None
    assert S.holm([0.01, 0.04, 0.5]) == [True, False, False]
    m = S.median_ci_sign(list(range(1, 11)))
    assert m["median"] == 5.5 and m["lo"] <= 5.5 <= m["hi"] and m["coverage"] >= 0.95
    assert S.prob_superiority([2.0, 0.5, 1.0, 3.0]) == 0.625
    assert math.isnan(S.sign_test([0, 0])["p"])


def test_training_converges_and_is_deterministic():
    d = make_data(get_target("f_T"), 1, 200, 300, n_val=100)
    recs = []
    for _ in range(2):
        m = model_for("B", [1, 1], 6)
        recs.append((train(m, d, seed=3, steps=300, check_every=50), m))
    (r, m), (r2, m2) = recs
    curve = [c[1] for c in r["curve"]]
    assert curve[-1] < 0.2 * curve[0] and r["rmse_train"] < 0.05 and not r["diverged"]
    assert r["rmse_train"] == r2["rmse_train"] and r["curve"] == r2["curve"]
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), m2.parameters()))


def test_training_stop_rule_on_validation():
    d = make_data(get_target("f_T"), 1, 200, 300, n_val=100)
    r = train(model_for("B", [1, 1], 6), d, seed=3, steps=2000, check_every=20, stop_tol=0.05)
    assert r["stop_metric"] == "val" and r["stopped_at"] < 2000 and r["rmse_val"] <= 0.05
