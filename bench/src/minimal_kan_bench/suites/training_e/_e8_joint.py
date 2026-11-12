"""Q2 of E8 (former ``run_e8_shape.joint_optimize``) and the shape-gradient checks, on ``minimal_kan.{nn,fit}``.

* ``joint`` -- KAN [1, 1] without base term, one edge in S(phi_theta) with the bounded trainable shape
  (``minimal_kan.fit.shape.make_reparam``: T = ``ReparamTrig``, H = ``ReparamHyp``, value = lambda h in
  ``ShapeRange()``), coefficients N(0, 0.1^2) from ``torch.Generator(seed)``; full-batch Adam (lr, epochs) through
  ``minimal_kan_bench.training.train`` with a check after EVERY step on the TEST data (``legacy_stop_on_test``,
  no stop tolerance: the test RMSE is only recorded).  Reported, as before: ``rmse`` = minimum of the test RMSE
  over the former log points (after steps 1, 26, 51, ..., and the last step; former ``ep % 25 == 0``, 0-based),
  and the shape of the FINAL state (``train`` restores its own report state afterwards, so the final shape is
  read in ``load_state_dict`` before the restore).  LEGACY: the minimum is taken over TEST errors, as published.
* ``grad_path`` -- former ``core.shape_estimation.verify_gradient_path``: F = sum omega_j(t)^2 on 3 points per
  interval, autograd dF/dtheta against the central difference in theta (eps 1e-6), cache in the graph.
* ``grad_decay`` -- former ``run_e810_fixups`` part E: d(lambda h)/d(theta) of ``BoundedShape`` at theta.
"""
from __future__ import annotations

from ...common._lib_internals import basis_is_static, generating_lam

from typing import Dict

import torch
import torch.nn as tnn

from minimal_kan import basis as MB
from minimal_kan import nn as N
from minimal_kan.fit.shape import BoundedShape, make_reparam

from ...training import train
from ._e4_fit import dataset
from ._e8_fit import RNG
from ._e8_targets import A, B, F64


class _Joint(tnn.Module):
    def __init__(self, fam: str, n: int, start_gh: float):
        super().__init__()
        h = (B - A) / n
        self.gen = make_reparam(fam, start_gh / h, h, RNG)
        spec = N.EdgeSpec(self.gen, n=int(n), a=A, b=B, check=False)
        self.kan = N.KAN([1, 1], spec, base=None, init=N.InitConfig("coef", 0.1))
        self.final_shape = None

    def forward(self, x):
        return self.kan(x)

    def reset_parameters(self, generator=None):
        self.kan.reset_parameters(generator)

    def shape(self):
        return float(self.gen.bounded()), float(generating_lam(self.gen)), self.gen.bounded.edge_proximity()

    def load_state_dict(self, state, *args, **kw):
        if self.final_shape is None:
            self.final_shape = self.shape()
        return super().load_state_dict(state, *args, **kw)


def joint(target, fam: str, n: int, start_gh: float, seed: int, epochs: int = 3000, lr: float = 1e-2,
          data_seed: int = 20240101, n_train: int = 1000, n_test: int = 2000) -> Dict[str, float]:
    data = dataset(lambda x: target(2.0 * x[..., 0] - 1.0), data_seed, n_train, n_test)
    model = _Joint(fam, n, start_gh)
    rec = train(model, data, seed=int(seed), init="generator", optimizer="adam", lr=lr, steps=int(epochs),
                check_every=1, stop_metric="test", legacy_stop_on_test=True, curve_points=10 ** 9)
    marks = {ep + 1 for ep in range(int(epochs)) if ep % 25 == 0 or ep == int(epochs) - 1}
    best = min(e for ep, e, _ in rec["curve"] if ep in marks)
    gh, phys, edge = model.final_shape if model.final_shape is not None else model.shape()
    return {"start_gh": start_gh, "final_gh": gh, "physical": phys, "rmse": best, "seconds": rec["seconds"],
            "edge": edge, "n_params": model.kan.n_trainable()}


def grad_path(fam: str, n: int, lam: float, eps: float = 1e-6) -> Dict[str, float]:
    """lam = physical gamma (T) or kappa (H) of the start point."""
    h = (B - A) / n

    def build(delta: float = 0.0):
        gen = make_reparam(fam, lam, h, RNG)
        if delta:
            with torch.no_grad():
                gen.bounded.theta += delta
        return MB.MinimalSplineBasis.uniform(int(n), A, B, gen, check=False), gen

    b, gen = build()
    t = torch.tensor([A + h * (k + f) for k in range(n) for f in (0.17, 0.51, 0.83)], dtype=F64)
    F = (b.dense(t) ** 2).sum()
    cache_in_graph = bool(F.requires_grad and not basis_is_static(b))
    grad = float(torch.autograd.grad(F, gen.bounded.theta)[0])

    def val(d):
        bb, _ = build(d)
        with torch.no_grad():
            return float((bb.dense(t) ** 2).sum())

    fd = (val(eps) - val(-eps)) / (2 * eps)
    rel = abs(fd - grad) / max(1.0, abs(fd))
    return {"grad": grad, "fd": fd, "rel_err": rel, "cache_in_graph": float(cache_in_graph),
            "passes": float(bool(cache_in_graph and abs(grad) > 1e-9 and rel < 1e-5))}


def grad_decay(theta: float) -> Dict[str, float]:
    bs = BoundedShape(RNG.lo + (RNG.hi - RNG.lo) * 0.5, RNG)
    with torch.no_grad():
        bs.theta.fill_(theta)
    v = bs()
    g = float(torch.autograd.grad(v, bs.theta)[0])
    return {"theta": theta, "value": float(v.detach()), "edge": bs.edge_proximity(), "grad": g}
