"""Regression contracts for row normalization and sample alignment."""
import numpy as np
import pytest
import torch

from minimal_kan.basis import MinimalSplineBasis, Poly
from minimal_kan.fit import evaluate, fit_edge, solve_linear_ode

DT = torch.float64


@pytest.mark.parametrize("scale", [1e-200, 1e200, 1e-310])
def test_ode_solution_invariant_to_equation_scale(scale):
    basis = MinimalSplineBasis.uniform(4, 0, 1, Poly())
    t = torch.linspace(0, 1, 41, dtype=DT)
    # u=t^2+2; both the operator and its RHS can be rescaled without
    # changing the equation or the boundary conditions.
    result = solve_linear_ode(basis, lambda x: (scale, 0, 0),
                              lambda x: scale * (x*x+2), t,
                              [(0, 0, 2), (1, 0, 3)])
    probe = np.linspace(0, 1, 73)
    assert result["rank"] == basis.n_basis
    assert np.isfinite(result["row_norm_max"]) and result["row_norm_max"] > 0
    assert np.isfinite(result["cond_rownorm"])
    assert result["residual"] < 1e-9
    np.testing.assert_allclose(evaluate(basis, result["coeffs"], probe), probe**2+2,
                               atol=1e-9, rtol=1e-9)


def test_collocation_without_boundary_rows():
    basis = MinimalSplineBasis.uniform(4, 0, 1, Poly())
    t = torch.linspace(0, 1, 41, dtype=DT)
    # A zeroth-order equation does not require boundary conditions.
    result = solve_linear_ode(basis, lambda x: (1, 0, 0), lambda x: x*x+2, t, [])
    assert result["rank"] == basis.n_basis
    probe = np.linspace(0, 1, 73)
    np.testing.assert_allclose(evaluate(basis, result["coeffs"], probe), probe**2+2,
                               atol=1e-12, rtol=1e-12)


def test_weighted_fit_does_not_broadcast_a_single_target():
    basis = MinimalSplineBasis.uniform(4, 0, 1, Poly())
    t = torch.linspace(0, 1, 41, dtype=DT)
    with pytest.raises(ValueError, match="one target per sample"):
        fit_edge(basis, t, [2.0], weights=torch.ones_like(t))
