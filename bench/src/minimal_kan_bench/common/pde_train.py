"""ES5 training core and metrics (former es5_train.py / es5_models.metrics): random init N(0, 0.1^2),
Adam 3000 x mult full-batch steps (lr 1e-3) then exactly 25 x mult LBFGS step calls (strong Wolfe);
fixed step counts, no early stop.  ``run_one`` returns one record in the former raw format.
"""
from __future__ import annotations

import math
import time

import torch

from minimal_kan.baselines.layers import EdgeKANLayer

from ..metrics import predict
from . import pde_models as M

VARIANTS = {"spec": ("A3-spec", "rand"), "spec-i": ("A3-spec", "i"), "B": ("A3-B", "rand"),
            "B-i": ("A3-B", "i"), "cub": ("KAN-cub", "rand"), "mlp": ("MLP", "rand"),
            "A1": ("A1", "lsq")}
DETERMINISTIC = ("spec-i", "B-i", "A1")
ADAM_STEPS, ADAM_LR, LBFGS_CALLS, INIT_STD = 3000, 1e-3, 25, 0.1
LBFGS_KW = dict(lr=1.0, max_iter=20, max_eval=25, history_size=100, tolerance_grad=0.0,
                tolerance_change=0.0, line_search_fn="strong_wolfe")


def _input_gradient(values, x):
    # A constant model (including a learned constant parameter) is valid.
    # Autograd represents its absent input dependence as None or no grad_fn.
    grad = (torch.autograd.grad(values.sum(), x, allow_unused=True)[0]
            if values.requires_grad else None)
    return torch.zeros_like(x) if grad is None else grad


@torch.enable_grad()
def metrics(net, pb, Xte, Xtr, lohi=None):
    Xe = Xte.detach().clone().requires_grad_(True)
    ue = pb.u(Xe)
    if ue.shape != Xe.shape[:-1]:
        raise ValueError("exact solution must give one scalar per PDE sample")
    de = _input_gradient(ue, Xe)
    X = Xte.detach().clone().requires_grad_(True)
    uh = predict(net, X, ue)
    du = _input_gradient(uh, X)
    uh, ue = uh.detach(), ue.detach()
    if not all(bool(torch.isfinite(v).all()) for v in (uh, ue, du, de)):
        raise FloatingPointError("non-finite PDE solution or input derivative")

    def rl2(a, b):
        return float(torch.linalg.norm(a - b) / torch.linalg.norm(b))

    out = dict(E=rl2(uh, ue), E_inf=float((uh - ue).abs().max() / ue.abs().max()),
               E_dx=rl2(du[:, 0], de[:, 0]), E_dy=rl2(du[:, 1], de[:, 1]),
               n_params=M.n_params(net), oor_frac=None)
    if lohi is not None:
        with torch.no_grad():
            Z = net.core[0](torch.cat([Xtr, Xte]) * net.s + net.o)
        if not bool(torch.isfinite(Z).all()):
            raise FloatingPointError("non-finite hidden values in PDE interval diagnostics")
        out["oor_frac"] = float(((Z < lohi[0]) | (Z > lohi[1])).double().mean(0).max())
    if not all(math.isfinite(v) for v in out.values() if isinstance(v, float)):
        raise FloatingPointError("non-finite PDE relative error (check the reference norm)")
    return out


@torch.no_grad()
def rand_init(net, seed, scale=1.0):
    """N(0, 0.1^2) on all trainable coefficients, one generator per seed; ``scale`` = 1 + eps (rule 3g)."""
    g = torch.Generator().manual_seed(int(seed))
    for m in net.modules():
        if isinstance(m, EdgeKANLayer):
            # former BasisKANLayer: one (n_out, n_basis) tensor per input, drawn in input order
            for p in range(m.n_in):
                m.coef[:, p, :].copy_(INIT_STD * torch.randn(m.n_out, m.n_basis, generator=g, dtype=m.coef.dtype))
        elif not list(m.children()):
            for p in m.parameters(recurse=False):
                if p.requires_grad:
                    p.copy_(INIT_STD * torch.randn(p.shape, generator=g, dtype=p.dtype))
    if scale != 1.0:
        scale_params(net, scale)


@torch.no_grad()
def scale_params(net, scale):
    for p in net.parameters():
        if p.requires_grad:
            p.mul_(scale)


def build(var, pb, Xtr, lo2, hi2, seed, scale=1.0):
    arch, init = VARIANTS[var]
    if arch == "A1":
        return M.fit_a1(pb, Xtr)
    if init == "i":
        net = M.s6a(pb, arch == "A3-spec", Xtr, lo2, hi2)
    elif arch == "MLP":
        torch.manual_seed(int(seed))
        net = M.mlp(pb, M.n_params(M.kan_a3(pb, False, lo2, hi2)))
    else:
        net = (M.kan_cub(pb, lo2, hi2, seed) if arch == "KAN-cub"
               else M.kan_a3(pb, arch == "A3-spec", lo2, hi2))
        rand_init(net, seed)
    if scale != 1.0:
        scale_params(net, scale)
    return net


def train(net, X, y, mult):
    """Adam ADAM_STEPS*mult full-batch steps, then exactly LBFGS_CALLS*mult LBFGS step calls."""
    def loss_fn():
        return torch.mean((predict(net, X, y) - y) ** 2)
    opt = torch.optim.Adam(net.parameters(), lr=ADAM_LR)
    for _ in range(ADAM_STEPS * mult):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
    opt = torch.optim.LBFGS(net.parameters(), **LBFGS_KW)

    def closure():
        opt.zero_grad()
        lv = loss_fn()
        lv.backward()
        return lv
    calls = 0
    for _ in range(LBFGS_CALLS * mult):
        opt.step(closure)
        calls += 1
    with torch.no_grad():
        return float(loss_fn()), calls


def run_one(var, pb, Xtr, Xte, lo2, hi2, seed, mult, scale=1.0):
    arch, init = VARIANTS[var]
    det, ts = var in DETERMINISTIC, time.time()
    lohi = None if arch in ("A1", "MLP") else (lo2, hi2)
    m, st, err, lf, nc, e0 = {}, "ok", None, None, 0, None
    try:
        net = build(var, pb, Xtr, lo2, hi2, seed, scale)
        if arch != "A1":
            if init == "i":
                e0 = metrics(net, pb, Xte, Xtr, lohi)["E"]
            lf, nc = train(net, Xtr, pb.u(Xtr), mult)
            if not math.isfinite(lf):
                raise FloatingPointError(f"loss_final={lf}")
        m = metrics(net, pb, Xte, Xtr, lohi)
        if not all(math.isfinite(v) for v in m.values() if isinstance(v, float)):
            raise FloatingPointError(f"non-finite metrics {m}")
    except Exception as ex:                                # noqa: BLE001
        m, st, err = {}, "error", repr(ex)
    oor = None if m.get("oor_frac") is None else m["oor_frac"] > 0.01
    return dict(
        exp="ES5", task=pb.task, param=pb.par, arch=arch, variant=var,
        init=init + ("+train" if init == "i" else ""), seed=None if det else seed, mode="a",
        budget=None if arch == "A1" else f"x{mult}",
        replicate_kind="none" if det else "seeds", n1=None if arch == "MLP" else 8,
        n2=None if arch in ("A1", "MLP") else 8, **m, oor=oor, E_init=e0, loss_final=lf,
        adam_steps=0 if arch == "A1" else ADAM_STEPS * mult, n_step_calls=nc,
        t_sec=time.time() - ts, t_kind="wall_clock", status=st, error=err,
        interval2=None if lohi is None else [lo2, hi2])
