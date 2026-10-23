"""Unit tests for T-ML-13 (continual learning): metrics, selection without test data, replay
buffer, EWC penalty, feature maps vs grant_bench.edges12, init variant (b), targets."""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "paper-ml", "T-ML-13"))
import t13core as T        # noqa: E402
import t13select as S      # noqa: E402
from minimal_kan.bench.grant_bench import edges12 as E          # noqa: E402
from minimal_kan.bench.grant_bench import modeL12_cfg as C      # noqa: E402

torch.set_num_threads(1)


def test_metrics_sign_and_values():
    R = np.array([[0.1, 1, 1, 1], [0.2, 0.1, 1, 1], [0.4, 0.2, 0.1, 1], [0.8, 0.4, 0.2, 0.1]])
    m = T.metrics(R)
    assert m["ACC_log"] == pytest.approx(np.mean(np.log10([0.8, 0.4, 0.2, 0.1])))
    assert m["ACC"] == pytest.approx(np.mean([0.8, 0.4, 0.2, 0.1]))
    # forgetting -> BWT_log > 0 (reversed sign w.r.t. LPR17)
    assert m["BWT_log"] == pytest.approx(np.mean([np.log10(8), np.log10(4), np.log10(2)]))
    assert m["F"] == pytest.approx(4.0)
    no = T.metrics(np.full((4, 4), 0.1))
    assert no["BWT_log"] == pytest.approx(0.0) and no["F"] == pytest.approx(1.0)


def test_metrics_F_skips_tiny_denominator():
    R = np.full((4, 4), 1e-3)
    R[0, 0] = 1e-15
    m = T.metrics(R)
    assert np.isfinite(m["F"]) and m["F"] == pytest.approx(1.0)


def test_val_criterion_uses_only_trained_tasks():
    Rv = np.full((2, 4), 1.0)
    Rv[1, :2] = [1e-2, 1e-4]
    assert T.val_criterion({"Rval": Rv}) == pytest.approx(-3.0)


class _Spy(T.TaskData):
    pass


def test_selection_never_touches_test_data(monkeypatch):
    calls = {"test": 0}
    real = T.rmse

    def spy(model, x, y):
        if getattr(x, "_is_test", False):
            calls["test"] += 1
        return real(model, x, y)

    class Arr(np.ndarray):
        _is_test = True

    def mk(s):
        ts = T.make_tasks("s_mid", s)
        for t in ts:
            t.test = (t.test[0].view(Arr), t.test[1])
        return ts
    monkeypatch.setattr(T, "rmse", spy)
    cell = {"tasks": mk, "widths": [1, 1], "K": 9}
    S._median_crit("cheb", C.stage1("cheb")[0], cell, 1e-2, 2, steps=3, seeds=(1,))
    S._median_crit("rbf", C.stage1("rbf")[0], cell, 1e-2, 2, "replay", B=50, steps=3, seeds=(1,))
    S._median_crit("rbf", C.stage1("rbf")[0], cell, 1e-2, 2, "ewc", lam=1.0, steps=3, seeds=(1,))
    assert calls["test"] == 0


def test_replay_buffer_sizes_and_disjoint_tasks():
    rng = np.random.default_rng(0)
    buf = T.ReplayBuffer(50, rng)
    assert buf.data() is None
    for t in range(3):
        x = np.full((800, 1), float(t))
        buf.add_task(x, x[:, 0])
    X, Y = buf.data()
    assert X.shape == (150, 1) and np.array_equal(np.bincount(X[:, 0].astype(int)), [50, 50, 50])
    x = np.arange(800.0)[:, None]
    b2 = T.ReplayBuffer(200, np.random.default_rng(1))
    b2.add_task(x, x[:, 0])
    assert len(np.unique(b2.data()[0])) == 200       # without replacement


def test_ewc_penalty_zero_at_anchor_and_quadratic():
    torch.manual_seed(0)
    model = T.KAN([1, 1], C.stage1("cheb")[0], 9)
    x = np.linspace(-1, -0.5, 50)[:, None]
    ewc = T.EWC(lam=2.0)
    ewc.add_task(model, x)
    F = ewc.terms[0][0]
    assert F.mean().item() == pytest.approx(1.0)        # mean-normalised Fisher (M3)
    assert ewc.penalty(model).item() == pytest.approx(0.0)
    with torch.no_grad():
        for q in model.parameters():
            q.add_(0.1)
    expected = 0.5 * 2.0 * float((F * 0.01).sum())
    assert ewc.penalty(model).item() == pytest.approx(expected, rel=1e-12)


def test_fisher_matches_loop():
    torch.manual_seed(1)
    model = T.KAN([2, 1], C.stage1("rbf")[0], 7)
    x = np.random.default_rng(0).uniform(-1, 1, (20, 2))
    F = T.fisher_diag(model, x)
    acc = None
    for n in range(20):
        model.zero_grad()
        model(torch.as_tensor(x[n:n + 1])).sum().backward()
        g = torch.cat([q.grad.reshape(-1) for q in model.parameters()]) ** 2
        acc = g if acc is None else acc + g
    ref = acc / 20
    assert torch.allclose(F, ref / ref.mean(), rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("method", ["phi_hat", "B", "bspl3", "cheb", "fourier_per", "rbf"])
def test_feature_fn_matches_edges12(method):
    for cfg in C.stage1(method)[:4]:
        K = 25
        if not C.admissible(cfg, K):
            continue
        s = C.to_spec(cfg, K)
        x = np.linspace(s.a, s.b, 301)
        got = T.feature_fn(cfg, K)(torch.as_tensor(x)).detach().numpy()
        assert np.max(np.abs(got - E.features(s, x))) < 1e-12


def test_init_b_equal_rms_across_bases():
    rms = []
    for m in ("phi_hat", "B", "cheb", "fourier_per", "rbf"):
        cfg = C.stage1(m)[1]
        K = 25
        if not C.admissible(cfg, K):
            continue
        torch.manual_seed(0)
        model = T.KAN([1, 1], cfg, K)
        r = []
        for seed in range(20):
            torch.manual_seed(seed)
            model = T.KAN([1, 1], cfg, K)
            with torch.no_grad():
                y = model(torch.linspace(-1, 1, 2001, dtype=T.DT)[:, None])
            r.append(float(torch.sqrt(((y - model.layers[0].bias) ** 2).mean())))
        rms.append(np.mean(r))
    assert max(rms) / min(rms) < 1.5


def test_targets_frequencies_declared():
    W = T.omegas()
    gs = T.lattice_gammas()
    for (k, w), n in zip(W.items(), T.NOMINAL):
        assert abs(w / n - 1) <= 0.2
        assert min(abs(w - g) / w for g in gs) >= 0.05
    for name in ("s_mid", "d_low", "R", "k"):
        _, f = T.target(name)
        assert np.max(np.abs(f(np.linspace(-1, 1, 20001)))) == pytest.approx(1.0)


def test_run_sequence_shapes_and_no_test_when_selecting():
    tasks = T.make_tasks("s_mid", 1)
    seq = T.run_sequence(lambda: T.KAN([1, 1], C.stage1("B")[0], 9), tasks, 1e-2, steps=3,
                         need_test=False)
    assert np.all(np.isnan(seq["R"])) and np.all(np.isfinite(seq["Rval"]))
    seq = T.run_sequence(lambda: T.KAN([1, 1], C.stage1("B")[0], 9), tasks, 1e-2, steps=3)
    assert np.all(np.isfinite(seq["R"]))


def test_mlp_params_within_10_percent():
    for widths, K in (([1, 1], 25), ([2, 1], 25), ([2, 5, 1], 12)):
        target = S.kan_params(widths, K)
        for d in (1, 2, 3, 4):
            w = T.mlp_width(widths[0], d, target)
            p = T.mlp_param_count(widths[0], d, w)
            ok = abs(p - target) / target <= 0.10
            assert ok == S.mlp_admissible({"depth": d}, widths, K)
    # at least 4 admissible MLP architectures in every cell
    for widths, K in (([1, 1], 25), ([2, 1], 25), ([2, 5, 1], 12)):
        assert sum(S.mlp_admissible(c, widths, K) for c in S.MLP_GRID) >= 4


def test_p3_amendment_grids_and_stable_frames():
    """p3 amendment (2026-10-22, before outcomes): lambda grid 1e-3..1e7, buffer adds 500;
    ms features use the stable T/H frames and agree with the old frames at moderate lambda*h."""
    import numpy as np
    import torch
    import t13core as T
    from minimal_kan.bench.grant_bench import edges12 as E
    from minimal_kan.bench.grant_bench import modeL12_cfg as C
    from minimal_kan.core.minimal_spline_basis import MinimalSplineBasis
    assert T.LAMBDA_GRID[0] == 1e-3 and T.LAMBDA_GRID[-1] == 1e7 and len(T.LAMBDA_GRID) == 11
    assert T.BUFFER_GRID == (50, 200, 500)
    t = torch.linspace(-1, 1, 101, dtype=torch.float64)
    for cfg in ({"kind": "ms", "a": -1.0, "b": 1.0, "family": "T", "gamma": 4.5},
                {"kind": "ms", "a": -1.0, "b": 1.0, "family": "H", "p": 1.0}):
        new = T.feature_fn(cfg, 25)(t)
        old = MinimalSplineBasis(E.ms_config(C.to_spec(cfg, 25))).basis(t)
        assert float((new - old).abs().max()) < 1e-11
        assert float((new.sum(1) - 1).abs().max()) < 1e-13
