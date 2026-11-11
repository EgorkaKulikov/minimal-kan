"""minimal_kan.fit.lsq and fit.qi against the older implementations (core.lsq_fit, kan2.lsq, kan2.qi).

Same data, same basis: coefficients, rmse, linf agree to <= 1e-12; kan2 functions are moved, so
their results are identical; QI against the direct solution.
"""
import math

import numpy as np
import pytest
import torch

from minimal_kan import basis as MB
from minimal_kan import fit as F
from minimal_kan.core.lsq_fit import lsq_fit_edge as core_lsq_fit_edge
from minimal_kan.core.minimal_spline_basis import BasisConfig
from minimal_kan.kan2 import lsq as K2L
from minimal_kan.kan2 import qi as K2Q

DT = torch.float64


def _target(t):
    return torch.sin(3.0 * t) + 0.3 * torch.exp(t)


CASES = [("B", {}, MB.Poly()), ("T", {"gamma": 1.7}, MB.LocalTrig(1.7)),
         ("H", {"p": 0.8, "q": 0.8}, MB.LocalHyp(0.8))]


@pytest.mark.parametrize("fam,kw,gen", CASES, ids=[c[0] for c in CASES])
def test_lsq_fit_function_matches_core(fam, kw, gen):
    n = 12
    old = core_lsq_fit_edge(BasisConfig(fam, n, **kw), _target, n_fit=801, n_eval=2001)
    new = F.lsq_fit_function(MB.MinimalSplineBasis.uniform(n, -1.0, 1.0, gen), _target,
                             n_fit=801, n_eval=2001)
    assert old.gate_ok and new.gate_ok
    assert float((old.coef - new.coef).abs().max()) <= 1e-12
    assert abs(old.rmse - new.rmse) <= 1e-12
    assert abs(old.linf - new.linf) <= 1e-12
    assert new.n_basis == old.n_basis == n + 2


def test_lsq_fit_function_admissible_rejects():
    B = MB.MinimalSplineBasis.uniform(8, -1.0, 1.0, MB.Poly())
    r = F.lsq_fit_function(B, _target, admissible=lambda b: False)
    assert not r.gate_ok and math.isnan(r.rmse) and "GATE REJECT" in str(r)
    sweep = F.lsq_sweep([B, B], _target, n_fit=201, n_eval=401)
    assert len(sweep) == 2 and sweep[0].rmse == sweep[1].rmse


def test_fit_edge_and_helpers_identical_to_kan2():
    B = MB.MinimalSplineBasis.uniform(10, 0.0, 2.0, MB.LocalTrig(1.3))
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0.0, 2.0, 300))
    y = np.cos(2.0 * t) + 0.1 * t ** 2
    w = rng.uniform(0.5, 1.5, 300)
    c_old, r_old = K2L.fit_edge(B, t, y, weights=w)
    c_new, r_new = F.fit_edge(B, t, y, weights=w)
    assert torch.equal(c_old, c_new) and r_old == r_new
    tt = np.linspace(0.0, 2.0, 51)
    for d in (0, 1, 2):
        assert np.array_equal(K2L.evaluate(B, c_new, tt, d), F.evaluate(B, c_new, tt, d))
    assert F.rel_l2(y, y) == (0.0, False) and F.rel_linf(np.zeros(3), np.zeros(3))[1]
    R = F.Reflected(B, 0.0, 2.0)
    assert np.allclose(F.design(R, [0.3], 1), -F.design(B, [1.7], 1), atol=0, rtol=0)


def test_solve_linear_ode_identical_to_kan2():
    # -u'' + u = (1 + pi^2) sin(pi t) on [0, 1], u(0) = u(1) = 0, exact u = sin(pi t)
    B = MB.MinimalSplineBasis.uniform(24, 0.0, 1.0, MB.Poly())
    colloc = torch.linspace(0.0, 1.0, 97, dtype=DT)
    def coeffs(t):
        return (torch.ones_like(t), torch.zeros_like(t), -torch.ones_like(t))
    def rhs(t):
        return (1.0 + math.pi ** 2) * torch.sin(math.pi * t)
    bc = [(0.0, 0, 0.0), (1.0, 0, 0.0)]
    old = K2L.solve_linear_ode(B, coeffs, rhs, colloc, bc)
    new = F.solve_linear_ode(B, coeffs, rhs, colloc, bc)
    assert torch.equal(old["coeffs"], new["coeffs"])
    assert {k: v for k, v in old.items() if k != "coeffs"} == \
        {k: v for k, v in new.items() if k != "coeffs"}
    tt = np.linspace(0.0, 1.0, 201)
    err, _ = F.rel_l2(F.evaluate(B, new["coeffs"], tt), np.sin(np.pi * tt))
    assert err < 1e-2   # quadratic collocation, n = 24: the solution is close to the exact one


@pytest.mark.parametrize("kind", ["theta", "schoenberg", "interp", "nodes"])
def test_qi_identical_to_kan2(kind):
    B = MB.MinimalSplineBasis.uniform(9, -1.0, 1.0, MB.LocalTrig(1.1))
    old, new = K2Q.make_qi(kind, B), F.make_qi(kind, B)
    assert torch.equal(old.points(), new.points()) and torch.equal(old.matrix(), new.matrix())


def test_qi_reproduces_space_and_matches_direct_solution():
    # 'theta' and 'interp' reproduce every element of the space: the result equals the coefficients
    # obtained by the direct solution of the interpolation problem
    B = MB.MinimalSplineBasis.uniform(11, -1.0, 1.0, MB.LocalHyp(0.9))
    c_true = torch.from_numpy(np.random.default_rng(1).normal(size=B.n_basis))
    def g(t):
        return B.dense(t) @ c_true
    for kind in ("theta", "interp"):
        c = F.qi_fit(B, g, kind)
        assert float((c - c_true).abs().max()) <= 1e-11
    Q = F.make_qi("interp", B)
    tau = Q.points()
    direct = torch.linalg.solve(B.dense(tau), g(tau))
    assert float((Q.apply(g(tau)) - direct).abs().max()) <= 1e-11
