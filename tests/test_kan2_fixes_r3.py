"""Регрессия ([внутр. документ], 17 клеток EP): нормировка вырожденных строк
коллокации в lsq.solve_linear_ode. «До» -- tau=0 (чистая l2-нормировка), «после» -- tau=1e-8."""
import inspect
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from kan2 import grids  # noqa: E402
from kan2.basis import MinimalSplineBasis  # noqa: E402
from kan2.families import ExpPair, Hyp, TExp  # noqa: E402
from kan2.generating import Trig  # noqa: E402
from kan2.lsq import Reflected, evaluate, rel_linf, solve_linear_ode  # noqa: E402


def _layer_u(eps):
    E = math.exp(-1.0 / eps)
    return lambda t: np.asarray(t) - (np.exp((np.asarray(t) - 1.0) / eps) - E) / (1.0 - E)


def _run(B, a, f, cp, u, lo, hi, T, tau):
    bc = [(lo, 0, float(u(lo))), (hi, 0, float(u(hi)))]
    s = solve_linear_ode(B, lambda t: a, f, cp, bc, tau=tau)
    with np.errstate(all="ignore"):
        uh = evaluate(B, s["coeffs"], T)
        fin = bool(np.isfinite(uh).all())
        err = rel_linf(uh, u(T))[0] if fin else float("nan")
    return s, fin, err


def _ep_min_case(eps=1e-3, N=8):
    """-eps u'' + u' = 1, u(0)=u(1)=0; EP(1/eps, 2/eps), отражённая к t=1;
    shishkin_right N=8; схема quarter {0.25, 0.75}h."""
    x = grids.shishkin_right(N, eps, a=0.0, b=1.0)
    B = Reflected(MinimalSplineBasis(1.0 - torch.flip(x, [0]), ExpPair(1 / eps, 2 / eps)),
                  0.0, 1.0)
    xn = x.detach().numpy()
    l, h = xn[:-1], np.diff(xn)
    cp = np.sort(np.concatenate([l + .25 * h, l + .75 * h]))
    T = np.unique(np.concatenate([np.linspace(0, 1, 4001), np.linspace(1 - 20 * eps, 1, 1001)]))
    return B, (0.0, 1.0, -eps), (lambda t: torch.ones_like(t)), cp, _layer_u(eps), 0.0, 1.0, T


def test_default_tau():
    assert inspect.signature(solve_linear_ode).parameters["tau"].default == 1e-8


def test_ep_degenerate_rows_bounded():
    case = _ep_min_case()
    s0, fin0, e0 = _run(*case, tau=0.0)
    s1, fin1, e1 = _run(*case, tau=1e-8)
    print(f"\nEP min before(tau=0): max|c|={s0['coef_max']:.2e} finite={fin0} err={e0:.2e} "
          f"cond={s0['cond']:.2e} n_degen={s0['n_degen']}")
    print(f"EP min after(tau=1e-8): max|c|={s1['coef_max']:.2e} finite={fin1} err={e1:.2e} "
          f"cond={s1['cond']:.2e} cond_raw={s1['cond_raw']:.2e} "
          f"cond_rownorm={s1['cond_rownorm']:.2e} n_degen={s1['n_degen']} "
          f"row_norm_max={s1['row_norm_max']:.2e} rank={s1['rank']}")
    assert s1["n_degen"] >= 1
    assert s1["coef_max"] < 1e6 and fin1


def _uniform_cp(x, theta):
    xn = x.detach().numpy()
    return np.concatenate([xn, xn[:-1] + theta * np.diff(xn)])


def _reg(name):
    """Задачи tests/test_competitors_lsq.py: T(3), H(2,2), погранслой TE(100) отражённый."""
    if name == "TE":
        eps, x = 1e-2, grids.uniform(16, 0.0, 1.0)
        B = Reflected(MinimalSplineBasis(x, TExp(1.0 / eps)), 0.0, 1.0)
        return B, x, (0.0, 1.0, -eps), (lambda t: torch.ones_like(t)), _layer_u(eps), 0.0, 1.0, .4, 1e-9
    x = grids.uniform(10, -1.0, 1.0)
    if name == "T3":
        return (MinimalSplineBasis(x, Trig(3.0)), x, (1.0, 0.0, 1.0),
                lambda t: -8.0 * torch.sin(3 * t), lambda t: np.sin(3 * np.asarray(t)),
                -1.0, 1.0, .5, 1e-10)
    return (MinimalSplineBasis(x, Hyp(2.0, 2.0)), x, (-4.0, 0.0, 1.0),
            lambda t: torch.zeros_like(t), lambda t: np.sinh(2 * np.asarray(t)),
            -1.0, 1.0, .5, 1e-10)


@pytest.mark.parametrize("name", ["T3", "H22", "TE"])
def test_regression_unchanged(name):
    B, x, a, f, u, lo, hi, theta, tol = _reg(name)
    cp, T = _uniform_cp(x, theta), np.linspace(lo, hi, 2001)
    s0, _, e0 = _run(B, a, f, cp, u, lo, hi, T, tau=0.0)
    s1, fin, e1 = _run(B, a, f, cp, u, lo, hi, T, tau=1e-8)
    print(f"\n{name}: n_degen={s1['n_degen']} err before={e0:.2e} after={e1:.2e} "
          f"cond={s1['cond']:.2e} cond_raw={s1['cond_raw']:.2e}")
    assert fin and s1["n_degen"] == 0 and e1 <= tol and e1 == e0
