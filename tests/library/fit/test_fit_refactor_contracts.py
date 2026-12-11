"""Fitting contracts with analytic and algebraic oracles, independent of golden files."""
import numpy as np
import pytest
import torch

from minimal_kan.basis import LocalTrig, MinimalSplineBasis, Poly, TExp, grid
from minimal_kan.fit import (Reflected, evaluate, fit_edge, lsq_fit_function,
                             make_qi, rel_l2, rel_linf, solve_linear_ode)
from minimal_kan.fit.lsq import _sampling_points

DT = torch.float64


def _quadratic(t):
    return 0.3 - 0.7 * t + 1.2 * t ** 2


def test_weighted_fit_ignores_zero_weight_outlier():
    basis = MinimalSplineBasis.uniform(6, -0.5, 1.5, Poly())
    t = torch.linspace(-0.5, 1.5, 47, dtype=DT)
    clean = _quadratic(t)
    y = clean.clone()
    y[13] += 100.0
    w = torch.linspace(0.2, 3.0, t.numel(), dtype=DT)
    w[13] = 0
    coef, residual = fit_edge(basis, t, y, weights=w)
    unweighted, _ = fit_edge(basis, t, y)
    probe = np.linspace(-0.5, 1.5, 89)
    assert residual < 1e-11
    np.testing.assert_allclose(evaluate(basis, coef, probe), _quadratic(probe), atol=1e-11, rtol=1e-11)
    assert np.max(np.abs(evaluate(basis, unweighted, probe) - _quadratic(probe))) > 0.1


def test_weighted_lsq_normal_equations_and_weight_scaling():
    basis = MinimalSplineBasis.uniform(5, 0, 1, LocalTrig(1.3))
    t = np.linspace(0, 1, 51)
    y = np.sin(9.1 * t) + 0.2 * t
    w = 0.2 + t ** 2 * 6
    coef, norm = fit_edge(basis, t, y, weights=w)
    mat = basis.dense(torch.from_numpy(t)).numpy()
    resid = mat @ coef.numpy() - y
    # First-order optimality for a weighted least-squares solution.
    np.testing.assert_allclose(mat.T @ (w * resid), 0, atol=1e-11, rtol=0)
    assert norm > 1e-3
    assert norm == pytest.approx(np.sqrt(np.dot(w, resid ** 2)), rel=1e-10)
    c_scaled, r_scaled = fit_edge(basis, t, y, weights=9 * w)
    torch.testing.assert_close(c_scaled, coef, atol=1e-11, rtol=1e-11)
    assert r_scaled == pytest.approx(3 * norm, rel=1e-10)


def test_lsq_result_reports_independent_evaluation_errors():
    basis = MinimalSplineBasis.uniform(5, 0, 1, Poly())
    target = lambda t: torch.sin(7 * t)
    result = lsq_fit_function(basis, target, n_fit=43, n_eval=137)
    t = torch.linspace(0, 1, 137, dtype=DT)
    err = basis.dense(t) @ result.coef - target(t)
    assert result.gate_ok and result.cond_error is None and result.cond >= 1
    assert result.n_basis == 7 and result.n == 5
    assert result.rmse > 1e-4
    assert result.rmse == pytest.approx(float(err.square().mean().sqrt()), rel=1e-10)
    assert result.linf == pytest.approx(float(err.abs().max()), rel=1e-10)


def test_ode_manufactured_solution_variable_coefficients_and_mixed_bc():
    basis = MinimalSplineBasis.uniform(7, 0, 1, Poly())
    # u=t^2+2t+3, L u=(1+t)u + (2-t)u' - (1+t^2)u''.
    def u(t):
        return t ** 2 + 2 * t + 3

    def coeffs(t):
        return 1 + t, 2 - t, -(1 + t ** 2)

    def rhs(t):
        return (1 + t) * u(t) + (2 - t) * (2 * t + 2) - 2 * (1 + t ** 2)

    t = torch.linspace(0, 1, 61, dtype=DT)
    result = solve_linear_ode(basis, coeffs, rhs, t, [(0, 0, 3), (1, 1, 4)], w_bc=7)
    assert result["rank"] == basis.n_basis and result["n_degen"] == 0
    assert np.isfinite(result["cond"]) and result["residual"] < 1e-10
    probe = np.linspace(0, 1, 101)
    for d, expected in enumerate((u(probe), 2 * probe + 2, np.full_like(probe, 2))):
        np.testing.assert_allclose(evaluate(basis, result["coeffs"], probe, d), expected,
                                   atol=2e-9, rtol=2e-9)


def test_reflected_basis_reproduces_right_boundary_layer_derivatives():
    a, b, rate = -0.5, 1.5, 2.3
    basis = Reflected(MinimalSplineBasis.uniform(7, a, b, TExp(rate)), a, b)
    t = np.linspace(a, b, 83)
    fn = lambda t: np.exp(-rate * (b - t))
    coef, residual = fit_edge(basis, t, fn(t))
    assert residual < 1e-11
    probe = np.linspace(a, b, 111)
    for d in (0, 1, 2):
        np.testing.assert_allclose(evaluate(basis, coef, probe, d), rate ** d * fn(probe),
                                   rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("kind", ["theta", "interp", "nodes", "schoenberg"])
def test_qi_reproduction_and_stencil_contract(kind):
    basis = MinimalSplineBasis(torch.tensor([-1, -0.7, -0.1, 0.2, 1], dtype=DT), LocalTrig(1.3))
    op = make_qi(kind, basis)
    tau, lam = op.points(), op.matrix()
    mat = basis.dense(tau)
    assert op.ok and lam.shape == (basis.n_basis, tau.numel())
    assert torch.all((tau >= -1) & (tau <= 1))
    if kind == "nodes":
        torch.testing.assert_close(tau, basis.x)
        torch.testing.assert_close(mat @ lam, torch.eye(tau.numel(), dtype=DT), atol=1e-10, rtol=1e-10)
    elif kind == "schoenberg":
        torch.testing.assert_close(lam, torch.eye(basis.n_basis, dtype=DT))
    else:
        torch.testing.assert_close(lam @ mat, torch.eye(basis.n_basis, dtype=DT), atol=1e-10, rtol=1e-10)
    # The full-rank and Schoenberg operators reproduce constant coefficients.
    if kind != "nodes":
        torch.testing.assert_close(op.apply(torch.ones_like(tau)), torch.ones(basis.n_basis, dtype=DT),
                                   atol=1e-10, rtol=1e-10)
    # Reconstruct the operator action from the public stencil.
    idx, weights = op.stencil()
    assert idx.shape == weights.shape == (basis.n_basis, op.stencil_width())
    assert torch.all(weights[idx < 0] == 0)
    values = torch.stack([torch.sin(tau), tau.square()])
    reconstructed = (values[:, idx.clamp_min(0)] * weights).sum(-1)
    torch.testing.assert_close(reconstructed, op.apply(values), atol=1e-11, rtol=1e-11)
    if kind == "nodes":
        torch.testing.assert_close(mat @ op.apply(torch.ones_like(tau)), torch.ones_like(tau),
                                   atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("metric,relative,absolute", [(rel_l2, np.sqrt(5) / 5, np.sqrt(2.5)),
                                                     (rel_linf, 0.5, 2.0)])
def test_relative_metrics_and_zero_target_fallback(metric, relative, absolute):
    value, fallback = metric([4.0, 2.0], [3.0, 4.0])
    assert not fallback and value == pytest.approx(relative)
    value, fallback = metric([1.0, -2.0], [0.0, 0.0])
    assert fallback and value == pytest.approx(absolute)


def test_lsq_resolves_tiny_shishkin_support_in_both_grids():
    x = grid.shishkin_left(8, 1e-6)
    basis = MinimalSplineBasis(x, Poly())
    samples = []

    def target(t):
        samples.append(t)
        return basis.dense(t)[:, 2]

    result = lsq_fit_function(basis, target)
    assert result.gate_ok and result.cond_error is None
    assert result.rmse < 1e-12 and result.linf < 1e-12
    expected_coef = torch.zeros(basis.n_basis, dtype=DT)
    expected_coef[2] = 1
    torch.testing.assert_close(result.coef, expected_coef, atol=1e-12, rtol=0)
    fit, evaluation = [t[(x[0] < t) & (t < x[1])] for t in samples]
    assert fit.numel() >= 3 and evaluation.numel() >= 3
    assert not torch.isin(fit, evaluation).any()


def test_lsq_supplemented_grid_preserves_domain_and_tiny_cell_mass():
    x = 2 * grid.shishkin_left(8, 1e-8)
    basis = MinimalSplineBasis(x, Poly())
    t, weights = _sampling_points(basis, 4001, (0.25, 0.5, 0.75))
    assert torch.all(t.diff() > 0) and torch.isin(x, t).all()
    assert torch.all(weights > 0)
    assert float(weights.sum()) == pytest.approx(1.0, rel=1e-14)
    # The trapezoidal rule integrates a linear ramp exactly, even in a tiny cell.
    ramp = (1 - t / x[1]).clamp_min(0)
    assert float(weights @ ramp) == pytest.approx(float(x[1] / (2 * x[-1])), rel=1e-14, abs=0)


def test_lsq_supplemented_fit_and_rmse_use_uniform_domain_measure():
    x = grid.shishkin_left(8, 1e-8)
    basis = MinimalSplineBasis(x, Poly())
    h = x[1] - x[0]
    samples = []

    def wave(t):
        return torch.where(t < h, torch.sin(5 * torch.pi * t / h), 0.0)

    def target(t):
        samples.append(t)
        return wave(t)

    result = lsq_fit_function(basis, target)
    assert result.gate_ok and result.cond_error is None
    t_fit, t_eval = samples
    a = basis.dense(t_fit)
    resid = a @ result.coef - wave(t_fit)
    # Stationarity of the quadrature-weighted fit, independently computed.
    np.testing.assert_allclose(np.trapezoid((a * resid[:, None]).numpy(), t_fit.numpy(), axis=0),
                               0, atol=1e-14, rtol=0)

    # Independent reference: 64-point Gauss–Legendre quadrature on each cell.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    steps = x.diff()[:, None]
    t = x[:-1, None] + torch.from_numpy((nodes + 1) / 2) * steps
    resid = basis.dense(t.flatten()) @ result.coef - wave(t.flatten())
    mean_sq = (steps * torch.from_numpy(weights / 2) * resid.reshape_as(t).square()).sum()
    assert result.rmse == pytest.approx(float(mean_sq.sqrt()), rel=0.01)
    assert result.linf == pytest.approx(float((basis.dense(t_eval) @ result.coef - wave(t_eval)).abs().max()))


def test_lsq_unresolved_design_does_not_report_accuracy():
    basis = MinimalSplineBasis.uniform(4, 0, 1, Poly())
    with pytest.warns(RuntimeWarning, match="rank-deficient design"):
        result = lsq_fit_function(basis, torch.zeros_like, n_fit=2)
    assert result.gate_ok and "rank-deficient" in result.cond_error
    assert np.isinf(result.cond) and np.isnan(result.rmse) and np.isnan(result.linf)
