#!/usr/bin/env python3
"""Short public-API example run against the *installed* minimal-kan wheel.

Executed by .github/workflows/package.yml in a clean venv (runtime deps only),
from a directory outside the checkout. No pytest, no bench, no repo files.
Numeric checks follow the library contracts: quasi-interpolation reproduces
constants when 1 lies in the generating space; refinement preserves the spline
(nested spaces / calibration relations); weighted LSQ cannot lose to zero coefficients.

Local rehearsal:
    python -m venv /tmp/kan-venv && /tmp/kan-venv/bin/pip install dist/*.whl
    cd "$(mktemp -d)" && /tmp/kan-venv/bin/python /path/to/tools/smoke_public_api.py
"""

from __future__ import annotations

import math
from importlib.metadata import version
from pathlib import Path

import torch

import minimal_kan
from minimal_kan import baselines
from minimal_kan import basis as B
from minimal_kan import fit as F
from minimal_kan import nn as N

# Mirror of the regression-gate probe check, but for the installed package:
# the import must resolve to site-packages, not to a source checkout.
pkg = Path(minimal_kan.__file__).resolve()
assert "site-packages" in pkg.parts, f"imported from {pkg}, not site-packages"
assert Path(baselines.__file__).resolve().is_relative_to(pkg.parent)
dist_version = version("minimal-kan")  # installed dist-info must be readable

torch.set_num_threads(1)
dt = torch.float64
nodes = torch.tensor([-1.0, -0.71, -0.16, 0.22, 0.53, 1.0], dtype=dt)
t = torch.linspace(-0.97, 0.97, 67, dtype=dt)
ti = t[(t > nodes[1]) & (t < nodes[-2])]  # strictly interior points

# Generators whose span contains constants (polynomial / trig / hyperbolic families).
CONSTANT_SPAN = {"Poly", "LocalTrig", "LocalHyp"}
generators = [
    ("Poly", B.Poly()),
    ("LocalTrig", B.LocalTrig(1.3)),
    ("LocalHyp", B.LocalHyp(0.8)),
    ("ExpPair", B.ExpPair(0.7, 1.9)),
    ("TExp", B.TExp(12.0)),
    ("ExpTrig", B.ExpTrig(0.4, 1.4)),
]

for name, gen in generators:
    b = B.MinimalSplineBasis(nodes, gen)
    for d in (0, 1, 2):
        v = b.dense(t, d)
        assert v.shape == (t.numel(), b.n_basis) and torch.isfinite(v).all(), (name, d)

    # QI operators reproduce constants exactly when 1 is in the generating space.
    for kind in ("theta", "interp", "nodes", "schoenberg"):
        qi = F.make_qi(kind, b)
        v = torch.ones_like(qi.points())
        c = qi.apply(v)
        assert torch.isfinite(c).all(), (name, kind)
        if kind == "nodes":
            at_pts = b.dense(qi.points()) @ c
            assert torch.allclose(at_pts, v, rtol=0.0, atol=1e-8), (name, kind)
        else:
            recon = b.dense(ti) @ c
            assert torch.isfinite(recon).all(), (name, kind)
            assert torch.allclose(recon, torch.ones_like(recon), rtol=0.0, atol=1e-8), (
                name,
                kind,
            )

    # Weighted LSQ: the optimum is at least as good as the zero coefficient vector.
    y, w = torch.sin(4 * t), 1 + t * t
    coef, residual = F.fit_edge(b, t, y, weights=w)
    err = (w * (y - b.dense(t) @ coef).square()).sum()
    err0 = (w * y.square()).sum()
    assert math.isfinite(float(residual)) and float(residual) >= 0.0, name
    assert err < 0.5 * err0, name

    # Refinement preserves the represented spline (nested spaces).
    c = torch.sin(torch.arange(b.n_basis, dtype=dt) * 0.73)
    new = torch.cat([nodes, (nodes[:-1] + nodes[1:]) / 2]).sort().values
    rc, rb = F.refine(b, c, new, return_basis=True)
    if name in CONSTANT_SPAN:
        assert torch.allclose(
            rb.dense(t) @ rc, b.dense(t) @ c, rtol=1e-8, atol=1e-10
        ), name

# KAN layer: init from functions, forward, autograd wrt inputs and shape, derivatives.
for param in ("coef", "nodal"):
    gen = B.LocalTrig(1.3, trainable=True)
    layer = N.KANLayer(2, 2, N.EdgeSpec(gen, nodes=nodes, param=param), base="silu")
    layer.init_from_function(
        [
            [lambda z: 0.3 * torch.sin(2 * z), lambda z: z * z],
            [lambda z: 0.2 * z, lambda z: torch.cos(3 * z)],
        ]
    )
    x = torch.stack([t, t.flip(0)], -1).requires_grad_()
    out = layer(x)
    gx, gs = torch.autograd.grad(out.square().mean(), (x, gen.gamma))
    for v in (out, gx, gs, layer.derivative(x, 1), layer.derivative(x, 2)):
        assert torch.isfinite(v).all(), param

# Random-init path: EdgeSpec(n=...) + reset_parameters.
layer = N.KANLayer(8, 8, N.EdgeSpec(B.LocalTrig(1.3), n=16))
layer.reset_parameters(torch.Generator().manual_seed(17))
out = layer(torch.linspace(-0.9, 0.9, 64 * 8, dtype=dt).reshape(64, 8))
assert out.shape == (64, 8) and torch.isfinite(out).all()

print(f"smoke OK: minimal-kan {dist_version} from {pkg}")

