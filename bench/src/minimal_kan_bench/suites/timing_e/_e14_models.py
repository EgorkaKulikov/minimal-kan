"""Models, data and approximation ceiling of the training-time study (former E14,
``experiments/paper-ml/E14/scripts/run_e14_timing.py``) on ``minimal_kan.{basis,nn,baselines}``.

One-layer network 1 -> 1, n + 2 coefficients per edge for every parametrisation: B = ``Poly``,
T_4 = ``LocalTrig(4)``, H_{3,3} = ``LocalHyp(3)`` (stable local frames; the former run used the classical
frames of ``minimal_kan.core`` -- same spaces), Chebyshev = ``baselines.structured_kan('chebyshev', n + 2)``
(former ``StructuredKAN``), B_ctrl = a second independent B instance (true eta = 0 by construction).
Initialisation: ``reset_parameters`` with a generator seeded 1 (former ``make_model``).

Data (former ``core.training.make_dataset`` with ``TrainConfig(dtype=float64)``): x ~ U[0, 1] from one
generator seeded 20240101 (1000 training, then 2000 test points), input u = 2x - 1, target normalised to
sup|f| = 1 on 201 points of [0, 1] (former ``normalize_target``).
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Tuple

import torch
from torch import Tensor

from minimal_kan import basis as MB
from minimal_kan.baselines.factories import structured_basis, structured_kan
from minimal_kan.nn import KAN, EdgeSpec

DT = torch.float64
A_LEFT, B_RIGHT = -1.0, 1.0


def _harm(x: Tensor) -> Tensor:
    return torch.sin(8.0 * x)


def _poly(x: Tensor) -> Tensor:
    u = 2.0 * x - 1.0
    return 1.0 + 0.5 * u - 0.8 * u * u


RAW_TARGETS: Dict[str, Callable[[Tensor], Tensor]] = {"harm1d": _harm, "poly1d": _poly}
FORMULAS = {"harm1d": "sin 8x, x in [0, 1] (in the space of T_4 on u = 2x - 1)",
            "poly1d": "1 + u/2 - 4u^2/5, u = 2x - 1 (in the space of B)"}


def target(name: str) -> Callable[[Tensor], Tensor]:
    """f(x) on [0, 1], normalised to sup|f| = 1 on 201 points (former normalize_target)."""
    f = RAW_TARGETS[name]
    s = 1.0 / float(f(torch.linspace(0, 1, 201, dtype=DT)).abs().max())
    return lambda x, _f=f, _s=s: _s * _f(x)


def make_data(name: str, seed: int = 20240101, n_tr: int = 1000, n_te: int = 2000) -> Tuple[Tensor, ...]:
    g = torch.Generator().manual_seed(int(seed))
    x_tr = torch.rand(n_tr, 1, generator=g, dtype=DT)
    x_te = torch.rand(n_te, 1, generator=g, dtype=DT)
    f = target(name)
    return 2.0 * x_tr - 1.0, f(x_tr[:, 0]), 2.0 * x_te - 1.0, f(x_te[:, 0])


def generating(family: str, gamma: float, kappa: float) -> MB.GeneratingFunction:
    if family in ("B", "B_ctrl"):
        return MB.Poly()
    if family == "T":
        return MB.LocalTrig(float(gamma))
    if family == "H":
        return MB.LocalHyp(float(kappa))
    raise ValueError(f"timing_e: unknown family {family!r}")


def make_model(family: str, n: int, gamma: float = 4.0, kappa: float = 3.0, seed: int = 1) -> torch.nn.Module:
    if family == "cheb":
        m = structured_kan([1, 1], "chebyshev", int(n) + 2)
    else:
        m = KAN([1, 1], EdgeSpec(generating(family, gamma, kappa), n=int(n), a=A_LEFT, b=B_RIGHT))
    m.reset_parameters(torch.Generator().manual_seed(int(seed)))
    return m


def n_coef(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def run_epochs(m, opt, x: Tensor, y: Tensor, epochs: int) -> None:
    for _ in range(int(epochs)):
        opt.zero_grad(set_to_none=True)
        loss = ((m(x).squeeze(-1) - y) ** 2).mean()
        loss.backward()
        opt.step()


def build_basis(family: str, n: int, gamma: float = 4.0, kappa: float = 3.0):
    """The object whose construction M3 times (minimal-spline basis on n uniform intervals)."""
    return MB.MinimalSplineBasis(MB.grid.uniform(int(n), A_LEFT, B_RIGHT), generating(family, gamma, kappa))


def ceiling_e0(family: str, n: int, name: str, gamma: float = 4.0, kappa: float = 3.0,
               n_fit: int = 4001, n_eval: int = 20011) -> float:
    """Direct LSQ error of one edge (former ``ceiling_e0``): fit on n_fit points of [-1, 1], RMSE on n_eval."""
    f = target(name)
    if family == "cheb":
        bas = structured_basis("chebyshev", int(n) + 2)
        design = bas
    else:
        bas = build_basis(family, n, gamma, kappa)
        design = bas.dense
    with torch.no_grad():
        t_fit = torch.linspace(A_LEFT, B_RIGHT, n_fit, dtype=DT)
        c = torch.linalg.lstsq(design(t_fit), f((t_fit + 1.0) * 0.5).unsqueeze(-1),
                               driver="gelsd").solution.squeeze(-1)
        t_ev = torch.linspace(A_LEFT, B_RIGHT, n_eval, dtype=DT)
        r = design(t_ev) @ c - f((t_ev + 1.0) * 0.5)
        return float(torch.sqrt((r ** 2).mean()))


def timed(fn: Callable[[], object]) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


__all__ = ["make_data", "make_model", "n_coef", "run_epochs", "build_basis", "ceiling_e0", "timed", "target",
           "FORMULAS", "DT"]
