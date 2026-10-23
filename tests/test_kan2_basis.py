"""Tests of kan2.basis.MinimalSplineBasis."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

from minimal_kan.kan2 import grids  # noqa: E402
from minimal_kan.kan2.basis import MinimalSplineBasis  # noqa: E402
from minimal_kan.kan2.families import ExpPair, ExpTrig, Hyp, TExp  # noqa: E402
from minimal_kan.kan2.generating import Poly, Trig  # noqa: E402

DT = torch.float64
FAMS = {"B": lambda: Poly(), "T2": lambda: Trig(2.0), "H22": lambda: Hyp(2.0, 2.0),
        "EP": lambda: ExpPair(1.0, 3.0), "TE": lambda: TExp(2.0),
        "ET": lambda: ExpTrig(1.0, 2.0)}


def make_grid(kind, n):
    if kind == "uniform":
        return grids.uniform(n)
    if kind == "shishkin":  # shishkin_right needs even N: n=5 -> 6
        return grids.shishkin_right(n + n % 2, 1e-2)
    if kind == "geometric":
        return grids.geometric(n, 0.8)
    return grids.random_perturbed(n, seed=7)


CASES = [(g, n, f) for g in ("uniform", "shishkin", "geometric", "random_perturbed")
         for n in (5, 20) for f in FAMS]


def pts(x, m=40):
    s = torch.linspace(0, 1, m, dtype=DT)[1:-1]
    inner = (x[:-1, None] + (x[1:] - x[:-1])[:, None] * s).reshape(-1)
    return torch.cat([x, inner])


@pytest.fixture(params=CASES, ids=lambda c: f"{c[0]}-n{c[1]}-{c[2]}")
def case(request):
    g, n, f = request.param
    x = make_grid(g, n)
    return MinimalSplineBasis(x, FAMS[f]()), x


def test_partition_of_unity(case):
    B, x = case
    W = B.eval(pts(x))
    assert (W.sum(-1) - 1).abs().max() <= 1e-12


def test_reproduction(case):
    B, x = case
    t = pts(x)
    k = B.interval_index(t)
    A, c = B.chain_columns()              # local frames, origin c[k] on I_k
    for d in (0, 1):
        lhs = (B.eval_on(t, k, d).unsqueeze(-1) * A[k]).sum(-2)
        rhs = B.gen.phi(t - c[k], d)
        err = (lhs - rhs).abs().max()
        scale = 1.0 + rhs.abs().max()
        assert err / scale <= 1e-11, (d, float(err))


def test_c1_jumps(case):
    B, x = case
    n = B.n
    xm = x[1:n]
    kr = torch.arange(1, n)
    for d in (0, 1):
        left = B.scatter(kr - 1, B.eval_on(xm, kr - 1, d))
        right = B.scatter(kr, B.eval_on(xm, kr, d))
        scale = 1.0 + right.abs().max()
        assert (left - right).abs().max() / scale <= 1e-11, d


def test_support(case):
    B, x = case
    t = pts(x)
    W = B.eval(t)
    xe = grids.extend_nodes(x, 2)          # x_{-2}..x_{n+2}
    for c in range(B.n_basis):             # column c <-> j = c-2
        lo, hi = xe[c], xe[c + 3]          # x_j, x_{j+3}
        out = (t < lo) | (t > hi)
        assert W[out, c].abs().max() == 0 if out.any() else True
    # vanishing at support ends (inside [a,b]) from both sides
    for d in (0, 1):
        for m in range(B.n + 1):
            for k in {max(m - 1, 0), min(m, B.n - 1)}:
                v = B.scatter(torch.tensor([k]), B.eval_on(x[m:m + 1], torch.tensor([k]), d))[0]
                # omega_m (col m+2) and omega_{m-3} (col m-1) vanish at x_m
                for c in (m + 2, m - 1):
                    if 0 <= c < B.n_basis:
                        assert abs(float(v[c])) <= 1e-12 * (1 + float(v.abs().max()))


def test_endpoint_clip_and_autograd():
    x = grids.random_perturbed(9, seed=3)
    B = MinimalSplineBasis(x, ExpTrig(1.0, 2.0))
    k, _ = B.eval_sparse(torch.tensor([0.0, 1.0, 1.5, -0.2], dtype=DT))
    assert k.tolist() == [0, 8, 8, 0]
    t = pts(x, 9)[x.numel():].clone().requires_grad_(True)
    w = torch.linspace(-1, 2, B.n_basis, dtype=DT) ** 2
    for d in (0, 1):
        g = torch.autograd.grad((B.eval(t, d) @ w).sum(), t)[0]
        ref = B.eval(t, d + 1) @ w
        assert (g - ref).abs().max() <= 1e-10 * (1 + ref.abs().max()), d


def test_trainable_shape_grad():
    B = MinimalSplineBasis(grids.uniform(8), TExp(2.0, trainable=True))
    B.eval(torch.linspace(0, 1, 50, dtype=DT))[:, 3].sum().backward()
    assert torch.isfinite(B.gen.lam.grad)


@pytest.mark.parametrize("n", [5, 20])
def test_match_mpmath_h22(n):
    """Arbiter for test_match_new_kan1[H-*]: uniform-grid closed form, 50 digits."""
    import mpmath as mp
    mp.mp.dps = 50
    B = MinimalSplineBasis(grids.uniform(n, -1.0, 1.0), Hyp(2.0, 2.0))
    t = torch.linspace(-1, 1, 201, dtype=DT)
    k, V = B.eval_sparse(t)
    h = mp.mpf(2) / n
    P = 2 * (mp.cosh(2 * h) - 1)
    err = 0.0
    for ti, ki, vi in zip(t.tolist(), k.tolist(), V.tolist()):
        u = mp.mpf(ti) - (-1 + ki * h)
        wk, wm2 = (mp.cosh(2 * u) - 1) / P, (mp.cosh(2 * (h - u)) - 1) / P
        for a, e in zip(vi, (wm2, 1 - wk - wm2, wk)):
            err = max(err, abs(float(mp.mpf(a) - e)))
    assert err <= 1e-15, err


@pytest.mark.parametrize("n", [5, 20])
@pytest.mark.parametrize("fam", ["B", "T", "H"])
def test_match_new_kan1(fam, n):
    """Arbiter -- mpmath (reference_mp): kan2 vs mp <= 1e-14 absolute (= 1e-15*max|omega|*10);
    kan2 vs the first-paper module src/minimal_spline_basis.py <= 5e-14 (its own error 1.3e-14 at H(2,2), n=20,
    tests/raw/mp-check-h22.txt)."""
    import minimal_kan.core.minimal_spline_basis as mk1
    from minimal_kan.kan2.reference_mp import basis_values
    kw = {"T": {"gamma": 2.0}, "H": {"p": 2.0, "q": 2.0}}.get(fam, {})
    ref = mk1.MinimalSplineBasis(mk1.BasisConfig(family=fam, n=n, a=-1.0, b=1.0, **kw))
    gen = {"B": Poly(), "T": Trig(2.0), "H": Hyp(2.0, 2.0)}[fam]
    par = {"B": (), "T": (2.0,), "H": (2.0, 2.0)}[fam]
    x = grids.uniform(n, -1.0, 1.0)
    B = MinimalSplineBasis(x, gen)
    t = torch.linspace(-1, 1, 1001, dtype=DT)
    for d in (0, 1):
        R = ref.basis(t, deriv=d)
        err = (B.eval(t, d) - R).abs().max() / max(1.0, float(R.abs().max()))
        assert err <= 5e-14, (d, float(err))
        k, V = B.eval_sparse(t, d)
        M = torch.tensor(basis_values(fam, par, x.tolist(), k.tolist(), t.tolist(), d),
                         dtype=DT)
        emp = float((V - M).abs().max())
        assert emp <= 1e-15 * float(M.abs().max()) * 10, (d, emp)
