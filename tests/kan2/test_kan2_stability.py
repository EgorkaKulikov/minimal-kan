"""Stability of kan2.basis at large rate*h against the mpmath reference.

TE(lam), EP(lam, 2 lam): lam*h in {0.1,1,5,10,20,50}; ET(beta/2, beta): beta*h in {0.1,1,3};
h = 1/n, n = 10, uniform and random perturbed grids on [0,1].
Basis: relative error max|omega - ref| / max|ref| <= 1e-13, deriv 0 and 1.
Chain columns: componentwise relative error vs reference_mp.chain_columns_mp <= 1e-13;
reproduction -- criterion 4.9 of the TZ: max_t|sum_j [a_j]_i omega_j(t) - phi_i(t)| <=
1e-12 * max_{t in [a,b]}|phi_i(t)|; the local error on I_k (frame c_k) is mapped to the
global frame by T(c_k), phi(t) = T(c_k) phi(t - c_k). Pointwise relative accuracy of
omega_{k-1} = 1 - omega_k - omega_{k-2} is a known limitation (src/implementation-notes.md).
The Wronskian check is on (analytic bounds in log form, wronskian_log_bound).
Run as a script to print the error table.
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]

from minimal_kan.kan2 import grids  # noqa: E402
from minimal_kan.kan2.basis import MinimalSplineBasis  # noqa: E402
from minimal_kan.kan2.families import ExpPair, ExpTrig, TExp  # noqa: E402
from minimal_kan.kan2.reference_mp import basis_values, chain_columns_mp  # noqa: E402

DT = torch.float64
N = 10
FRAC = (0.0, 1e-3, 0.1, 0.3, 0.5, 0.7, 0.9, 1 - 1e-3)


def family(fam, zh):
    s = zh * N                                  # rate for h = 1/n
    if fam == "TE":
        return TExp(s), ("TE", (s,))
    if fam == "EP":
        return ExpPair(s, 2 * s), ("EP", (s, 2 * s))
    return ExpTrig(s / 2, s), ("ET", (s / 2, s))


def grid(kind):
    return grids.uniform(N) if kind == "uniform" else grids.random_perturbed(N, seed=11)


def points(x):
    h = x[1:] - x[:-1]
    t = torch.cat([x[:-1] + f * h for f in FRAC] + [x[-1:]])
    return t


def basis_error(fam, zh, kind, deriv):
    gen, (name, par) = family(fam, zh)
    x = grid(kind)
    B = MinimalSplineBasis(x, gen, check=True)
    t = points(x)
    k, V = B.eval_sparse(t, deriv)
    R = torch.tensor(basis_values(name, par, x.tolist(), k.tolist(), t.tolist(), deriv),
                     dtype=DT)
    return float((V - R).abs().max() / R.abs().max())


def column_error(fam, zh, kind):
    gen, (name, par) = family(fam, zh)
    x = grid(kind)
    A, _ = MinimalSplineBasis(x, gen, check=True).chain_columns()
    R = torch.tensor(chain_columns_mp(name, par, x.tolist()), dtype=DT)
    return float(((A - R).abs() / (R.abs() + 1e-300)).max())


def frame_matrix(gen, c):
    """T(c) with phi(t) = T(c) phi(t - c) for EP, TE, ET; shape (..., 3, 3)."""
    o, z = torch.ones_like(c), torch.zeros_like(c)
    if isinstance(gen, ExpPair):
        rows = [[o, z, z], [z, torch.exp(-gen.p * c), z], [z, z, torch.exp(-gen.q * c)]]
    elif isinstance(gen, TExp):
        rows = [[o, z, z], [c, o, z], [z, z, torch.exp(-gen.lam * c)]]
    else:
        e = torch.exp(-gen.alpha * c)
        co, si = e * torch.cos(gen.beta * c), e * torch.sin(gen.beta * c)
        rows = [[o, z, z], [z, co, -si], [z, si, co]]
    return torch.stack([torch.stack(r, -1) for r in rows], -2)


def chain_error(fam, zh, kind, deriv):
    """Criterion 4.9: max_t|global error_i| / max_{t in [a,b]}|phi_i^{(d)}(t)|."""
    gen, _ = family(fam, zh)
    x = grid(kind)
    B = MinimalSplineBasis(x, gen, check=True)
    t = points(x)
    k, V = B.eval_sparse(t, deriv)
    A, c = B.chain_columns()
    lhs = (V.unsqueeze(-1) * A[k]).sum(-2)
    rhs = gen.phi(t - c[k], deriv)
    err = (frame_matrix(gen, c[k]) @ (lhs - rhs).unsqueeze(-1)).squeeze(-1).abs()
    phimax = gen.phi(t, deriv).abs().amax(0)          # max over [a,b] (sample points)
    phimax = torch.where(phimax > 0, phimax, phimax.max())   # phi_0' = 0: max over i
    return float((err.amax(0) / phimax).max())


ZH = {"TE": (0.1, 1, 5, 10, 20, 50), "EP": (0.1, 1, 5, 10, 20, 50), "ET": (0.1, 1, 3)}
CASES = [(f, z, g) for f in ZH for z in ZH[f] for g in ("uniform", "random")]


@pytest.mark.parametrize("fam,zh,kind", CASES)
def test_basis_vs_mpmath(fam, zh, kind):
    for d in (0, 1):
        e = basis_error(fam, zh, kind, d)
        assert e <= 1e-13, (d, e)


@pytest.mark.parametrize("fam,zh,kind", CASES)
def test_chain_reproduction(fam, zh, kind):
    e = column_error(fam, zh, kind)
    assert e <= 1e-13, ("columns", e)
    for d in (0, 1):
        e = chain_error(fam, zh, kind, d)
        assert e <= 1e-12, (d, e)


if __name__ == "__main__":
    print("fam  zh    grid     basis d0 basis d1 columns  repr d0  repr d1")
    for f, z, g in CASES:
        r = ([basis_error(f, z, g, d) for d in (0, 1)] + [column_error(f, z, g)]
             + [chain_error(f, z, g, d) for d in (0, 1)])
        print(f"{f:4s} {z:<5g} {g:8s} " + " ".join(f"{v:.2e}" for v in r))
