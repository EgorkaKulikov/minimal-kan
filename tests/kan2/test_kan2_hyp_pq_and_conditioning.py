"""Regression tests for validation findings F1, F2 ([внутр. документ])."""
import sys
from pathlib import Path

import mpmath as mp
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]

from minimal_kan.kan2 import grids  # noqa: E402
from minimal_kan.kan2 import reference_mp as R  # noqa: E402
from minimal_kan.kan2.basis import MinimalSplineBasis  # noqa: E402
from minimal_kan.kan2.families import Hyp, TExp  # noqa: E402
from minimal_kan.kan2.generating import Poly, Trig  # noqa: E402
from minimal_kan.kan2.qi import make_qi  # noqa: E402

DT = torch.float64
PQ = (0.7, 1.3)


def _phi_d2(fam, par, s, d):
    """reference_mp.phi plus d=2 for H (the oracle has d in {0,1} only)."""
    if d == 2 and fam == "H":
        p, q = par
        return (0, p * p * mp.sinh(p * s), q * q * mp.cosh(q * s))
    return _PHI0(fam, par, s, d)


_PHI0 = R.phi


def hgrid(name):
    if name.startswith("shishkin"):
        return grids.shishkin_right(16, float(name.split("_")[1]), a=-1.0, b=1.0)
    seed = int(name.split("_")[1])
    return grids.random_perturbed(6 + 3 * seed, seed=seed, mu=10.0, a=-1.0, b=1.0)


def rel_err(x, deriv):
    """max over I_k of max|lib - ref| / max|ref| on I_k (three pieces, 7 points)."""
    B = MinimalSplineBasis(x, Hyp(*PQ))
    ks, ts = [], []
    for k in range(B.n):
        for s in (0.0, 0.1, 0.37, 0.5, 0.81, 0.999, 1.0):
            ks.append(k)
            ts.append(float(x[k]) + s * (float(x[k + 1]) - float(x[k])))
    R.phi = _phi_d2
    try:
        ref = torch.tensor(R.basis_values("H", PQ, x.tolist(), ks, ts, deriv=deriv), dtype=DT)
    finally:
        R.phi = _PHI0
    lib = B.eval_on(torch.tensor(ts, dtype=DT), torch.tensor(ks), deriv)
    k = torch.tensor(ks)
    worst = 0.0
    for kk in range(B.n):
        m = k == kk
        worst = max(worst, float((lib[m] - ref[m]).abs().max() / ref[m].abs().max()))
    return worst


@pytest.mark.parametrize("deriv", [0, 1, 2])
@pytest.mark.parametrize("g", ["shishkin_1e-2", "shishkin_1e-4", "shishkin_1e-6",
                               "random_1", "random_2", "random_3", "random_4"])
def test_f1_hyp_pq_small_steps(g, deriv):
    """F1: H(0.7,1.3) on strongly graded grids vs mpmath, relative 1e-12 per interval."""
    err = rel_err(hgrid(g), deriv)
    assert err <= 1e-12, err


def test_f1_hyp_pq_partition_and_reproduction():
    x = grids.shishkin_right(16, 1e-6, a=-1.0, b=1.0)
    B = MinimalSplineBasis(x, Hyp(*PQ))
    t = torch.linspace(-1.0, 1.0, 2001, dtype=DT)
    t = torch.cat([t, torch.linspace(float(x[8]), 1.0, 2001, dtype=DT)])
    assert float((B.eval(t).sum(-1) - 1).abs().max()) <= 1e-13
    A, c = B.chain_columns()
    k, vals = B.eval_sparse(t)
    F = (vals.unsqueeze(-1) * A[k]).sum(-2)
    G = B.gen.phi(t)
    err = (F - G).abs().amax(0) / G.abs().amax(0)
    assert float(err.max()) <= 1e-12, err.tolist()


def te_shishkin(eps):
    return MinimalSplineBasis(grids.shishkin_right(16, eps), TExp(1e3))


@pytest.mark.parametrize("eps", [1e-2, 1e-4, 1e-6])
def test_f2_ill_conditioned_raises(eps):
    """Before the fix: ||Lambda|| up to 1.6e32, ||Lambda A - I|| up to 1.5e16, silently."""
    with pytest.raises(ValueError, match="cond"):
        make_qi("interp", te_shishkin(eps))


@pytest.mark.parametrize("eps", [1e-2, 1e-4, 1e-6])
def test_f2_nodes_checked(eps):
    """'nodes' (n+1 node values, A of full row rank): A Lambda = I_{n+1} is checked."""
    Q = make_qi("nodes", te_shishkin(eps))
    assert Q.ok and Q.diagnostics["defect"] <= 1e-10 and Q.diagnostics["cond_A"] <= 1e12


def test_f2_nonstrict_warns_and_flags():
    with pytest.warns(RuntimeWarning):
        Q = make_qi("interp", te_shishkin(1e-4), strict=False)
    assert not Q.ok
    assert Q.diagnostics["cond_A"] > 1e12


@pytest.mark.parametrize("eps", [1e-2, 1e-4, 1e-6])
def test_f2_theta_passes_check_on_same_grid(eps):
    Q = make_qi("theta", te_shishkin(eps))
    assert Q.ok and Q.diagnostics["defect"] <= 1e-10


@pytest.mark.parametrize("kind", ["theta", "interp", "nodes"])
@pytest.mark.parametrize("gen", [Poly, lambda: Trig(2.0), lambda: TExp(2.0)])
def test_f2_well_conditioned_ok(kind, gen):
    Q = make_qi(kind, MinimalSplineBasis(grids.uniform(20), gen()))
    assert Q.ok and Q.diagnostics["defect"] <= 1e-10
    if kind != "theta":
        assert Q.diagnostics["cond_A"] <= 1e12
