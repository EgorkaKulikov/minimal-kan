"""E4b pieces: alternative classes of the initial function g_0 (former ``run_e4b_init.py``, copied verbatim)
and the model of one cell under an initialisation scheme and a class of g_0.

'trig' is the library's own g_0 (``minimal_kan.nn.init.reference_functions``: random trigonometric series,
scheme 'function'); 'poly' and 'piecewise' replace it after the library initialisation, with the same
projection on the basis (``minimal_kan.nn.init.project_to_basis``), only the class of g_0 differs.
"""
from __future__ import annotations

import torch
from torch import Tensor

from minimal_kan.nn.init import project_to_basis

from ._e4_fit import F64, make_model


def g0_poly(t: Tensor, n_out: int, n_in: int, a: float, b: float,
            sigma: float, gen: torch.Generator, degree: int = 5) -> Tensor:
    s = (t - a) / (b - a) * 2.0 - 1.0
    powers = torch.stack([s ** k for k in range(1, degree + 1)])
    c = torch.empty(degree, n_out, n_in, dtype=t.dtype).normal_(0., 1., generator=gen)
    g = torch.einsum("kt,kqp->tqp", powers, c)
    return g * (sigma / g.std(dim=0, keepdim=True).clamp_min(1e-300))


def g0_piecewise(t: Tensor, n_out: int, n_in: int, a: float, b: float,
                 sigma: float, gen: torch.Generator, n_knots: int = 7) -> Tensor:
    knots = torch.linspace(a, b, n_knots, dtype=t.dtype)
    vals = torch.empty(n_knots, n_out, n_in, dtype=t.dtype).normal_(0., 1., generator=gen)
    idx = torch.clamp(torch.searchsorted(knots.contiguous(), t.contiguous()) - 1,
                      0, n_knots - 2)
    t0, t1 = knots[idx], knots[idx + 1]
    w = ((t - t0) / (t1 - t0)).unsqueeze(-1).unsqueeze(-1)
    g = vals[idx] * (1 - w) + vals[idx + 1] * w
    return g * (sigma / g.std(dim=0, keepdim=True).clamp_min(1e-300))


G0_CLASSES = {"trig": None, "poly": g0_poly, "piecewise": g0_piecewise}


def build_model(fam: str, value, n: int, scheme: str, g0_class: str, seed: int):
    """Former ``build_model``: library init with the seed, then (scheme 'function', g_0 not 'trig') the
    projection of the alternative g_0 drawn with a fresh generator of the same seed."""
    m = make_model(fam, value, n, scheme)
    m.reset_parameters(torch.Generator().manual_seed(int(seed)))
    if scheme == "function" and g0_class != "trig":
        fn = G0_CLASSES[g0_class]
        gen2 = torch.Generator().manual_seed(int(seed))
        sigma, n_fit = m.layers[0].init.sigma, m.layers[0].init.n_fit
        with torch.no_grad():
            for lay in m.layers:
                t_fit = torch.linspace(-1.0, 1.0, n_fit, dtype=F64)
                g0 = fn(t_fit, lay.n_out, lay.n_in, -1.0, 1.0, sigma, gen2)
                coef, resid = project_to_basis(lay.basis_of(0, 0), g0, t_fit)
                lay.params[0].copy_(coef.reshape(lay.params[0].shape))
                lay.init_projection_resid = resid
    return m
