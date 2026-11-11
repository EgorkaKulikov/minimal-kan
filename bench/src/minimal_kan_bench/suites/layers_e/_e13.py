"""Direct least squares versus gradient training for one layer (former ``E13/scripts/run_e13_direct.py``
and ``run_e13_matched.py``), on ``minimal_kan.{basis,nn}``.

A one-layer network d -> 1 (d = 2) is linear in all its coefficients, so the coefficients are found by one
linear least-squares problem with the design [A_1 | A_2] (rank-deficient by construction: the constant lies in
every edge space; minimum-norm solution, gelsd), or by gradient training (Adam, LBFGS) of the same layer with
the same number d(n + 2) of coefficients.  All procedures see the same data (1000 training points, 2000 test
points, uniform on [-1, 1]^2, one generator seeded 20240101) and report the test RMSE.

Edges: B = ``Poly``, T_gamma = ``LocalTrig(gamma)``, H_{kappa,kappa} = ``LocalHyp(kappa)`` (stable local frames;
the former runs used the classical frames of ``minimal_kan.core`` -- same spaces, see MIGRATION.md).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from minimal_kan import basis as MB
from minimal_kan.nn import KAN, EdgeSpec, KANLayer

DT = torch.float64
A_LEFT, B_RIGHT = -1.0, 1.0


def t_harm(x: Tensor) -> Tensor:
    """(sin 8 x1 + cos 8 x2) / 2 (in V_{T,8} per coordinate)."""
    return (torch.sin(8.0 * x[..., 0]) + torch.cos(8.0 * x[..., 1])) / 2.0


def t_runge(x: Tensor) -> Tensor:
    """(1/(1 + 25 x1^2) + 1/(1 + 25 x2^2)) / 2 (outside all generating spaces)."""
    return (1.0 / (1.0 + 25.0 * x[..., 0] ** 2) + 1.0 / (1.0 + 25.0 * x[..., 1] ** 2)) / 2.0


TARGETS = {"harm": t_harm, "runge": t_runge}


def generating(family: str, shape: Optional[float]) -> MB.GeneratingFunction:
    if family == "B":
        return MB.Poly()
    if family == "T":
        return MB.LocalTrig(float(shape))
    if family == "H":
        return MB.LocalHyp(float(shape))
    raise ValueError(f"e13: unknown family {family!r} (B, T, H)")


def edge(family: str, shape: Optional[float], n: int) -> EdgeSpec:
    return EdgeSpec(generating(family, shape), n=int(n), a=A_LEFT, b=B_RIGHT)


def make_data(name: str, seed: int = 20240101, n_tr: int = 1000, n_te: int = 2000) -> Tuple[Tensor, ...]:
    g = torch.Generator().manual_seed(int(seed))
    x_tr = torch.rand(n_tr, 2, generator=g, dtype=DT) * 2.0 - 1.0
    x_te = torch.rand(n_te, 2, generator=g, dtype=DT) * 2.0 - 1.0
    f = TARGETS[name]
    return x_tr, f(x_tr), x_te, f(x_te)


def rmse(pred: Tensor, y: Tensor) -> float:
    return float(torch.sqrt(((pred - y) ** 2).mean()))


def design(layer: KANLayer, x: Tensor) -> Tensor:
    """(N, d (n + 2)): blocks of the edge bases by coordinate."""
    return torch.cat([layer.basis_of(0, p).dense(x[:, p].contiguous()) for p in range(x.shape[1])], dim=1)


def direct_solve(family: str, shape: Optional[float], n: int, data, repeats: int = 5,
                 with_cond: bool = True) -> Dict[str, float]:
    """(a) Direct solve: design + gelsd, timed ``repeats`` times (median and max/min spread reported)."""
    x_tr, y_tr, x_te, y_te = data
    layer = KANLayer(2, 1, edge(family, shape, n))
    times: List[float] = []
    coef = None
    with torch.no_grad():
        for _ in range(int(repeats)):
            t0 = time.perf_counter()
            A = design(layer, x_tr)
            coef = torch.linalg.lstsq(A, y_tr.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
            times.append(time.perf_counter() - t0)
        err = rmse(design(layer, x_te) @ coef, y_te)
        times.sort()
        out = {"n_coef": int(coef.numel()), "rmse": err, "sec_median": times[len(times) // 2],
               "sec_spread": times[-1] / max(times[0], 1e-12)}
        if with_cond:
            out["cond"] = float(torch.linalg.cond(design(layer, x_tr)))
    return out


def grad_train(family: str, shape: Optional[float], n: int, data, epochs: int, opt_name: str, lr: float,
               seed: int = 1, max_iter: int = 20, history_size: int = 50) -> Dict[str, float]:
    """(b, c) Full-batch gradient training of the same layer (no base term), coefficients c ~ N(0, 0.1^2)
    drawn from a generator seeded ``seed``; Adam: one step per epoch; LBFGS: ``epochs`` steps of at most
    ``max_iter`` iterations each (strong Wolfe line search)."""
    x_tr, y_tr, x_te, y_te = data
    model = KAN([2, 1], edge(family, shape, n))
    model.reset_parameters(torch.Generator().manual_seed(int(seed)))
    if opt_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    elif opt_name == "lbfgs":
        opt = torch.optim.LBFGS(model.parameters(), lr=lr, max_iter=int(max_iter), history_size=int(history_size),
                                line_search_fn="strong_wolfe")
    else:
        raise ValueError(f"e13: unknown optimiser {opt_name!r}")
    t0 = time.perf_counter()
    for _ in range(int(epochs)):
        def closure():
            opt.zero_grad(set_to_none=True)
            loss = ((model(x_tr).squeeze(-1) - y_tr) ** 2).mean()
            loss.backward()
            return loss
        if opt_name == "lbfgs":
            opt.step(closure)
        else:
            closure()
            opt.step()
    sec = time.perf_counter() - t0
    with torch.no_grad():
        err = rmse(model(x_te).squeeze(-1), y_te)
    return {"n_coef": sum(p.numel() for p in model.parameters()), "rmse": err, "sec": sec}


def stream_points(seed: int, skip_sizes: Sequence[int], n_points: int = 64) -> Tensor:
    """Probe points of the linearity check: the former run drew them from the global generator (seeded
    ``seed`` at import) after the N(0, 0.1^2) initial draws of every model built before (one draw of
    ``size`` numbers per model, ``skip_sizes``); this replays that stream position."""
    g = torch.Generator().manual_seed(int(seed))
    for s in skip_sizes:
        torch.empty(int(s), dtype=DT).normal_(0.0, 0.1, generator=g)
    return torch.rand(int(n_points), 2, generator=g, dtype=DT) * 2 - 1


def linearity(widths: Sequence[int], family: str, shape: Optional[float], n: int, seed: int,
              x: Tensor) -> Dict[str, float]:
    """H-C: y(2c) / y(c) for all coefficients scaled by 2 (= 2 exactly iff the output is linear in them)."""
    m = KAN(list(widths), edge(family, shape, n))
    m.reset_parameters(torch.Generator().manual_seed(int(seed)))
    with torch.no_grad():
        y1 = m(x).clone()
        for p in m.parameters():
            p.mul_(2.0)
        y2 = m(x).clone()
    q = y2 / y1
    return {"scale_ratio": float(q.median()), "scale_dev": float((q - 2.0).abs().max())}


def residual_term(family: str, shape: Optional[float], n: int, data) -> Dict[str, float]:
    """H-D: the base term w_b silu(x_p) keeps the output linear in (c, w_b): direct solve of the extended
    design [A_1 | A_2 | silu(x_1) | silu(x_2)]."""
    x_tr, y_tr, x_te, y_te = data
    layer = KANLayer(2, 1, edge(family, shape, n))

    def silu(t: Tensor) -> Tensor:
        return t * torch.sigmoid(t)
    with torch.no_grad():
        A_tr = torch.cat([design(layer, x_tr), silu(x_tr[:, 0:1]), silu(x_tr[:, 1:2])], dim=1)
        A_te = torch.cat([design(layer, x_te), silu(x_te[:, 0:1]), silu(x_te[:, 1:2])], dim=1)
        c = torch.linalg.lstsq(A_tr, y_tr.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        return {"rmse_with_base": rmse(A_te @ c, y_te)}
