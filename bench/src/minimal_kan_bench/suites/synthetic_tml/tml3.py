"""T-ML-3 r6 (+ p6b, p7) and its admission ladder (former experiments/paper-ml/T-ML-3/{tml3_p6.py,
run_tml3_edges.py, analyse_ladder.py}); shared with T-ML-3-rest (same setup on other targets).

Setup (identical for every variant and control): network [2, w, 1], w in {2, 5}; FIRST layer = the varied
family on [-1, 1], n1 = 20 (B, T, H, EP, ET: ``minimal_kan.nn.KANLayer``; controls Chebyshev n1 + 2 and cubic B
grid n1 -> n1 + 3: ``minimal_kan.baselines``); SECOND layer always quadratic B (``minimal_kan.basis.Poly``),
n2 = 20 on [-3, 3]; no base term.  Init: the same normalised draws xi ~ N(0, 1) from torch.Generator(seed),
layer by layer; 'random' = 0.3 xi everywhere, 'random-scaled' (variant (b)) = sigma_phi xi in the first layer,
sigma_phi = 0.3 s_B / s_phi, s_phi = sqrt(mean_x sum_j w_j(x)^2) over 2001 points.  Schedule: Adam, lr 1e-2 ->
1e-4 cosine over 20000 epochs, full batch, float64, then LBFGS (strong Wolfe, history 50, <= 500 iterations)
from the best Adam state; reported point = minimal training RMSE over every Adam epoch and LBFGS evaluation.
learned: RMSE_test <= 1e-3 and second-layer clip share <= 1 %.  pi: share of significant first-layer edges
whose affine distance to the own component is <= 0.1 of the distance to the foreign set (r3 measure).
Ladder: L1 (one start), L2 (best of starts s, s+100, s+200 by training RMSE), L3 (L2 on width 5 only).
E_floor (M4): least squares of a * own components in the first layer, second layer by least squares.

Batches of the task ``synthetic-jobs`` (protocol ``tml3``; stored raw = the former raw/<file>):
  floor          21 deterministic rows (target, variant)            raw/p6-floor.json
  L1-scaled      84 jobs, ladder 1, random-scaled, code before the LBFGS-fix (tolerances 1e-14 / 1e-16)
  L2-scaled      84 jobs, ladder 2, random-scaled                    raw/p6-pilot-L2-scaled.jsonl
  L3-equiv       42 jobs = the width-5 rows of L2 (ladder 3 = L2 on w = 5)  raw/p6-pilot-L3-equiv-from-L2.jsonl
  L3-scaled      42 jobs planned, 4 stored (run stopped)             raw/p6-pilot-L3-scaled.jsonl
  L1-variant-a   84 jobs planned, 44 stored, init 'random' (variant (a), code before random-scaled)
  r3-pilot       14 jobs of the superseded r3 setup (n = 10 everywhere, Adam 5000)  raw/pilot.jsonl
"""
from __future__ import annotations

from ...common.jsonio import jsonable

from ...common._lib_internals import edge_slots

import json
import math
import statistics as st
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from ...methods import generating_for
from . import Protocol, _node, _path, _read_jsonl, data_tuple, protocol, target

F64 = torch.float64
SIGMA_C = 0.3
INIT_MODES = ("random", "random-scaled")
N_SCALE_PTS = 2001
SCALES = (0.5, 1.0, 1.5)
FLOOR_EXCL = 3e-4
LEARN_TOL, CLIP_TOL = 1e-3, 0.01
PILOT_TARGETS = ("sep2d_harm3", "comp2d_harm", "sep2d_et")
WIDTH_HID = (2, 5)
SPLINE_FAMILIES = ("B", "T", "H", "EP", "ET")
VARIANTS = SPLINE_FAMILIES + ("cheb", "cubicB")
LBFGS_TOL_FIXED = (0.0, 0.0)          # LBFGS-fix 2026-10-21
LBFGS_TOL_LEGACY = (1e-14, 1e-16)     # before the fix: stopped after one evaluation at |g|^2 ~ 1e-18

# -- r3 edge measure (former run_tml3_edges.py, verbatim) ---------------------------------------------------
TP = torch.linspace(-1.0, 1.0, 2000, dtype=F64)
_e, _s, _c = torch.exp, torch.sin, torch.cos
FOREIGN = {
    "t": lambda t: t, "t^2": lambda t: t * t,
    "sin(4t+4)": lambda t: _s(4 * t + 4), "cos(4t+4)": lambda t: _c(4 * t + 4),
    "sin 3t": lambda t: _s(3 * t), "cos 3t": lambda t: _c(3 * t),
    "sinh 3t": lambda t: torch.sinh(3 * t), "cosh 3t": lambda t: torch.cosh(3 * t),
    "e^-t sin(1.4t+0.4)": lambda t: _e(-t) * _s(1.4 * t + 0.4),
    "e^-t cos 1.4t": lambda t: _e(-t) * _c(1.4 * t),
}
# target -> (own components (coordinate 1, coordinate 2), own family, s*)
TARGETS = {
    "sep2d_harm": (("sin(4t+4)", "cos(4t+4)"), "T", {"gamma": 4.0}),
    "comp2d_harm": (("t", "t"), "T", {"gamma": 4.0}),
    "sep2d_harm3": (("sin 3t", "cos 3t"), "T", {"gamma": 3.0}),
    "sep2d_exp": (("sinh 3t", "cosh 3t"), "H", {"kappa": 3.0}),
    "comp2d_exp": (("t", "t"), "H", {"kappa": 3.0}),
    "sep2d_et": (("e^-t sin(1.4t+0.4)", "e^-t cos 1.4t"), "ET", {"mu": 1.0, "gamma": 1.4}),
}


def D(g, f):
    """Relative affine distance min_{a,b} ||g - a - b f|| / ||g - mean g||."""
    A = torch.stack([torch.ones_like(f), f], dim=1)
    sol = torch.linalg.lstsq(A, g[:, None], driver="gelsd").solution
    r = g - (A @ sol)[:, 0]
    den = float(torch.linalg.norm(g - g.mean()))
    return float(torch.linalg.norm(r)) / den if den > 0 else float("nan")


def _affine_equal(f1, f2):
    return D(f1, f2) < 1e-10


def edge_scores(g, own_name):
    """(D_own, D_for, argmin name over F') for one edge g on TP."""
    fo = FOREIGN[own_name](TP)
    d_own = D(g, fo)
    if bool((fo > 0).all()):
        d_own = min(d_own, D(g, torch.log(fo)))
    best, best_name = float("inf"), None
    for k, fn in FOREIGN.items():
        f = fn(TP)
        if k == own_name or _affine_equal(f, fo):
            continue
        v = D(g, f)
        if v < best:
            best, best_name = v, k
    return d_own, best, best_name


# -- network [2, w, 1] of r6 on the library ------------------------------------------------------------------
def _ms_layer(n_in: int, n_out: int, gen, n: int, a: float, b: float):
    from minimal_kan import nn as N
    return N.KANLayer(n_in, n_out, N.EdgeSpec(gen, n=int(n), a=a, b=b), base=None)


def _first_layer(variant: str, w: int, n1: int, shape: Optional[Dict[str, float]]):
    from minimal_kan import baselines as BL
    if variant in SPLINE_FAMILIES:
        return _ms_layer(2, w, generating_for(variant, **(shape or {})), n1, -1.0, 1.0)
    if variant == "cheb":
        return BL.structured_kan_layer(2, w, "chebyshev", n1 + 2, -1.0, 1.0, use_base=False)
    if variant == "cubicB":
        return BL.bspline_kan_layer(2, w, grid_size=n1, order=3, a=-1.0, b=1.0, use_base=False)
    raise ValueError(variant)


def _set_coef(lay, coef: torch.Tensor) -> None:
    """Coefficients (n_out, n_in, m) of a layer (KANLayer: by edge; EdgeKANLayer: the tensor)."""
    with torch.no_grad():
        if hasattr(lay, "params"):
            for (q, p), (g, r) in edge_slots(lay):
                lay.params[g][r].copy_(coef[q, p, :lay.params[g].shape[1]])
        else:
            lay.coef.copy_(coef)


class TwoLayerKAN(nn.Module):
    """[2, w, 1]: first layer of the varied family on [-1, 1], second layer B on [-dom, dom]."""

    def __init__(self, variant: str, w: int, n1: int = 20, n2: int = 20, dom: float = 3.0,
                 shape: Optional[Dict[str, float]] = None):
        super().__init__()
        from minimal_kan import basis as BS
        self.variant, self.w, self.n1, self.n2, self.dom = variant, int(w), n1, n2, float(dom)
        l0 = _first_layer(variant, self.w, n1, shape)
        l1 = _ms_layer(self.w, 1, BS.Poly(), n2, -self.dom, self.dom)
        self.layers = nn.ModuleList([l0, l1])

    def hidden(self, x):
        return self.layers[0](x)

    def forward(self, x):
        return self.layers[1](self.layers[0](x))

    def coef_shape(self, k: int) -> Tuple[int, int, int]:
        lay = self.layers[k]
        return tuple(lay.coef.shape)

    def init_random(self, seed: int, sigma: float = SIGMA_C, mode: str = "random") -> None:
        """B1 / rule 13: the same normalised draws xi ~ N(0, 1) for every variant, drawn layer by layer
        in the (n_out, n_in, m) order of the former layers; 'random-scaled' scales the first layer."""
        if mode not in INIT_MODES:
            raise ValueError(mode)
        g = torch.Generator().manual_seed(int(seed))
        for k, lay in enumerate(self.layers):
            xi = torch.empty(self.coef_shape(k), dtype=F64).normal_(0.0, 1.0, generator=g)
            sc = first_layer_sigma(self.variant, self.n1, sigma) if (k == 0 and mode == "random-scaled") else sigma
            _set_coef(lay, xi * sc)

    def features0(self, t):
        """(T, m0) first-layer basis at points t (T,)."""
        lay = self.layers[0]
        if hasattr(lay, "params"):
            return lay.bases[0].eval(t)
        return lay.features(t[:, None])[:, 0, :]

    def features1(self, z):
        return self.layers[1].bases[0].eval(z)

    def edges0(self, t):
        """(T, w, 2) first-layer edge functions."""
        return torch.einsum("ti,qpi->tqp", self.features0(t), self.layers[0].coef)


_SCALE_CACHE: Dict[Tuple[str, int], float] = {}


def basis_size(variant: str, n1: int = 20) -> float:
    """s_phi = sqrt(mean_x sum_j w_j(x)^2) over N_SCALE_PTS uniform points of [-1, 1] (default shape)."""
    key = (variant, int(n1))
    if key not in _SCALE_CACHE:
        m = TwoLayerKAN(variant, 1, n1=n1)
        t = torch.linspace(-1.0, 1.0, N_SCALE_PTS, dtype=F64)
        with torch.no_grad():
            f = m.features0(t)
        _SCALE_CACHE[key] = float(torch.sqrt((f ** 2).sum(dim=1).mean()))
    return _SCALE_CACHE[key]


def first_layer_sigma(variant: str, n1: int = 20, sigma_c: float = SIGMA_C) -> float:
    """sigma_phi = sigma_0 / s_phi with sigma_0 = sigma_c * s_B (so that B is unchanged)."""
    return sigma_c * basis_size("B", n1) / basis_size(variant, n1)


def init_rms(model: TwoLayerKAN, npts: int = N_SCALE_PTS) -> float:
    t = torch.linspace(-1.0, 1.0, npts, dtype=F64)
    with torch.no_grad():
        e = model.edges0(t)
    return float(torch.sqrt((e ** 2).mean()))


def clip_share(model: TwoLayerKAN, x) -> float:
    with torch.no_grad():
        z = model.hidden(x)
        return float((z.abs() > model.dom).sum().item()) / z.numel()


def edge_record(G, own: Sequence[str]) -> Dict[str, object]:
    """pi of the edges G (T, n_out, n_in) on TP (r3 measure; significant: amplitude > 1e-3)."""
    edges = []
    for q in range(G.shape[1]):
        for p in range(G.shape[2]):
            g = G[:, q, p]
            amp = float((g - g.mean()).abs().max())
            sig = amp > 1e-3
            d_own, d_for, nm = edge_scores(g, own[p]) if sig else (float("nan"),) * 2 + (None,)
            edges.append({"q": q, "p": p, "amp": amp, "significant": sig, "D_own": d_own,
                          "D_for": d_for, "nearest_foreign": nm,
                          "own_closer": bool(sig and d_own <= 0.1 * d_for)})
    sig = [e for e in edges if e["significant"]]
    pi = (sum(e["own_closer"] for e in sig) / len(sig)) if sig else float("nan")
    return {"pi": pi, "n_significant": len(sig), "edges": edges}


def pi_of(model: TwoLayerKAN, own: Sequence[str]) -> Dict[str, object]:
    with torch.no_grad():
        G = model.edges0(TP)
    return edge_record(G, own)


# -- training: Adam (cosine) + LBFGS, reported point = minimal training RMSE (former train_p6) -------------
def _mse(model, x, y):
    return ((model(x).squeeze(-1) - y) ** 2).mean()


def _rmse(model, x, y) -> float:
    with torch.no_grad():
        return float(torch.sqrt(_mse(model, x, y)))


def make_lbfgs(params, max_iter: int, tol: Tuple[float, float] = LBFGS_TOL_FIXED) -> torch.optim.LBFGS:
    return torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=50,
                             line_search_fn="strong_wolfe", tolerance_grad=tol[0], tolerance_change=tol[1])


def train_p6(model: TwoLayerKAN, data, seed: int, epochs: int = 20000, lbfgs_iter: int = 500,
             lr0: float = 1e-2, lr1: float = 1e-4, init_mode: str = "random",
             lbfgs_fix: bool = True) -> Dict[str, object]:
    """Adam cosine lr0 -> lr1 over ``epochs``, then LBFGS from the best Adam state.  The training loss is
    tracked at every Adam epoch (before the step) and every LBFGS evaluation; the minimum is restored.
    ``lbfgs_fix=False``: the tolerances 1e-14 / 1e-16 of the code before the LBFGS-fix (batch L1-scaled);
    its records then have no ``lbfgs_iters`` / ``lbfgs_tol``."""
    x_tr, y_tr, x_te, y_te = data
    model.init_random(seed, mode=init_mode)
    best = {"train": float("inf"), "where": "init"}
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def track(loss_val: float, where: str):
        e = math.sqrt(loss_val) if loss_val >= 0 else float("nan")
        if math.isfinite(e) and e < best["train"]:
            best["train"], best["where"] = e, where
            state.update({k: v.detach().clone() for k, v in model.state_dict().items()})
        return math.isfinite(e)

    t0 = time.perf_counter()
    opt = torch.optim.Adam(model.parameters(), lr=lr0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr1)
    diverged, curve = False, []
    for ep in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        loss = _mse(model, x_tr, y_tr)
        if not track(float(loss.detach()), f"adam:{ep - 1}"):
            diverged = True
            break
        loss.backward()
        opt.step()
        sch.step()
        if ep % 1000 == 0:
            curve.append((ep, math.sqrt(float(loss.detach()))))
    if not diverged:
        track(float(_mse(model, x_tr, y_tr).detach()), f"adam:{epochs}")
    adam_best = best["train"]
    adam_secs = time.perf_counter() - t0
    lbfgs_evals, lbfgs_iters = 0, 0
    if not diverged and lbfgs_iter > 0:
        model.load_state_dict(state)
        lb = make_lbfgs(model.parameters(), lbfgs_iter, LBFGS_TOL_FIXED if lbfgs_fix else LBFGS_TOL_LEGACY)

        def closure():
            nonlocal lbfgs_evals
            lb.zero_grad(set_to_none=True)
            loss_ = _mse(model, x_tr, y_tr)
            lbfgs_evals += 1
            track(float(loss_.detach()), f"lbfgs:{lbfgs_evals}")
            loss_.backward()
            return loss_
        try:
            lb.step(closure)
        except RuntimeError as exc:  # recorded, the best state is kept
            curve.append(("lbfgs_error", str(exc)[:120]))
        lbfgs_iters = int(lb.state[lb._params[0]].get("n_iter", 0))
    secs = time.perf_counter() - t0
    model.load_state_dict(state)
    out = {"seed": seed, "epochs": epochs, "lbfgs_iter": lbfgs_iter, "diverged": diverged,
           "report_point": "min_train_rmse", "best_at": best["where"],
           "rmse_train": _rmse(model, x_tr, y_tr), "rmse_test": _rmse(model, x_te, y_te),
           "rmse_train_adam_best": adam_best, "lbfgs_evals": lbfgs_evals}
    if lbfgs_fix:
        out.update(lbfgs_iters=lbfgs_iters, lbfgs_tol="zero (LBFGS-fix 2026-10-21)")
    out.update(seconds=secs, seconds_adam=adam_secs, curve=curve)
    return out


# -- E_floor (T-ML-3-p6, M4; former floor_rmse) --------------------------------------------------------------
def _own_fns(tg: str):
    own = TARGETS[tg][0]
    out = []
    for nm in own:
        f = FOREIGN[nm]
        s = float(f(TP).abs().max())
        out.append(lambda t, f=f, s=s: f(t) / s)
    return own, out


def floor_rmse(tg: str, variant: str, n1: int = 20, n2: int = 20, dom: float = 3.0,
               scales: Sequence[float] = SCALES, data=None) -> Dict[str, object]:
    """E_floor of (target, variant) for [2,2,1] (upper bound for [2,5,1]): first layer = least squares of
    a u_p (u_p = f_p / sup|f_p|; hidden a(u_1 + u_2), a(u_1 - u_2) for sep, a(u_1 + u_2), 0 for comp), second
    layer = least squares on the training data; scales with |hidden| > dom invalid; min test RMSE."""
    fam, s_star = TARGETS[tg][1], TARGETS[tg][2]
    shape = s_star if variant == fam else None
    x_tr, y_tr, x_te, y_te = data if data is not None else data_tuple(target(tg))
    m = TwoLayerKAN(variant, 2, n1, n2, dom, shape)
    A0 = m.features0(TP)
    _, us = _own_fns(tg)
    cu = [torch.linalg.lstsq(A0, u(TP)[:, None], driver="gelsd").solution[:, 0] for u in us]
    rows = []
    for a in scales:
        c = torch.zeros(m.coef_shape(0), dtype=F64)
        c[0, 0], c[0, 1] = a * cu[0], a * cu[1]
        if not tg.startswith("comp"):
            c[1, 0], c[1, 1] = a * cu[0], -a * cu[1]
        _set_coef(m.layers[0], c)
        with torch.no_grad():
            z_tr, z_te = m.hidden(x_tr), m.hidden(x_te)
        zmax = float(max(z_tr.abs().max(), z_te.abs().max()))
        if zmax > dom:
            rows.append({"a": a, "valid": False, "max_hidden": zmax})
            continue
        Ftr = torch.cat([m.features1(z_tr[:, q]) for q in range(2)], dim=1)
        Fte = torch.cat([m.features1(z_te[:, q]) for q in range(2)], dim=1)
        sol = torch.linalg.lstsq(Ftr, y_tr[:, None], driver="gelsd").solution
        e_tr = float(torch.sqrt(((Ftr @ sol)[:, 0] - y_tr).pow(2).mean()))
        e_te = float(torch.sqrt(((Fte @ sol)[:, 0] - y_te).pow(2).mean()))
        rows.append({"a": a, "valid": True, "max_hidden": zmax, "rmse_train": e_tr, "rmse_test": e_te})
    valid = [r for r in rows if r["valid"]]
    e_floor = min((r["rmse_test"] for r in valid), default=float("nan"))
    return {"target": tg, "variant": variant, "shape": shape, "scales": rows,
            "E_floor_221": e_floor, "E_floor_251_upper": e_floor,
            "excluded_from_admission": bool(not math.isfinite(e_floor) or e_floor > FLOOR_EXCL)}


# -- jobs (former one_start, worker, plan) -------------------------------------------------------------------
# batch -> (ladder, double, init, LBFGS-fix, record keys of the code version of the published batch, raw file)
#   keys "r6": code before random-scaled (no init / rms_init / s_phi / sigma_phi, no lbfgs_iters / lbfgs_tol)
#   keys "scaled": random-scaled, before the LBFGS-fix (no lbfgs_iters / lbfgs_tol); "fixed": current
BATCHES = {
    "L1-variant-a": (1, False, "random", False, "r6", "p6-pilot-L1-variant-a/p6-pilot-L1.jsonl"),
    "L1-scaled": (1, False, "random-scaled", False, "scaled", "p6-pilot-L1-scaled.jsonl"),
    "L2-scaled": (2, False, "random-scaled", True, "fixed", "p6-pilot-L2-scaled.jsonl"),
    "L3-equiv": (2, False, "random-scaled", True, "fixed", "p6-pilot-L3-equiv-from-L2.jsonl"),
    "L3-scaled": (3, False, "random-scaled", True, "fixed", "p6-pilot-L3-scaled.jsonl"),
}
FLOOR_ARGS = {"n1": 20, "n2": 20, "domain2": 3.0, "second_layer": "B", "init": "random", "sigma_c": 0.3,
              "schedule": "cosine-lbfgs"}


def one_start(tg: str, variant: str, w: int, seed: int, epochs: int, lbfgs_iter: int,
              args: Dict[str, object], lbfgs_fix: bool = True, keys: str = "fixed") -> Dict[str, object]:
    own, fam, s_star = TARGETS[tg]
    shape = s_star if variant == fam else None
    data = data_tuple(target(tg))
    m = TwoLayerKAN(variant, w, int(args["n1"]), int(args["n2"]), float(args["domain2"]), shape)
    init_mode = str(args.get("init", "random"))
    m.init_random(seed, mode=init_mode)
    pi0 = pi_of(m, own)
    clip0 = clip_share(m, data[0])
    rms0 = init_rms(m)
    r = train_p6(m, data, seed, epochs, lbfgs_iter, init_mode=init_mode, lbfgs_fix=lbfgs_fix)
    pi1 = pi_of(m, own)
    clip1 = clip_share(m, data[0])
    r.update({"shape": shape, "pi": pi1["pi"], "n_significant": pi1["n_significant"],
              "edges": pi1["edges"], "pi_init": pi0["pi"], "n_significant_init": pi0["n_significant"],
              "clip_train_init": clip0, "clip_train": clip1})
    if keys != "r6":
        r.update({"init": init_mode, "rms_init": rms0, "s_phi": basis_size(variant, int(args["n1"])),
                  "sigma_phi": (first_layer_sigma(variant, int(args["n1"])) if init_mode == "random-scaled"
                                else SIGMA_C)})
    r["learned"] = bool(r["rmse_test"] <= LEARN_TOL and clip1 <= CLIP_TOL and not r["diverged"])
    return r


def worker(job: Dict[str, Any], lbfgs_fix: bool = True, keys: str = "fixed") -> Dict[str, object]:
    starts = job["starts"]
    runs = [one_start(job["target"], job["variant"], job["w"], s, job["epochs"], job["lbfgs_iter"],
                      job["args"], lbfgs_fix, keys) for s in starts]
    i = min(range(len(runs)), key=lambda k: runs[k]["rmse_train"]
            if math.isfinite(runs[k]["rmse_train"]) else float("inf"))
    best = dict(runs[i])
    best["chosen_start"] = starts[i]
    best["starts"] = [{"seed": s, "rmse_train": r["rmse_train"], "rmse_test": r["rmse_test"],
                       "learned": r["learned"]} for s, r in zip(starts, runs)]
    return best


def plan(mode: str, ladder: int, double: bool, targets: Sequence[str],
         args: Dict[str, object]) -> List[Dict[str, object]]:
    widths = (5,) if ladder == 3 else WIDTH_HID
    if double:
        seeds, epochs, lbfgs_iter = (1, 2), 40000, 1000
    else:
        seeds = (1, 2) if mode == "pilot" else tuple(range(1, 11))
        epochs, lbfgs_iter = 20000, 500
    jobs = []
    for tg in targets:
        for w in widths:
            for v in VARIANTS:
                for s in seeds:
                    starts = [s] if ladder == 1 else [s, s + 100, s + 200]
                    tag = f"L{ladder}" + ("-double" if double else "")
                    jobs.append({"id": f"{tg}|2-{w}-1|{v}|{s}|{tag}", "target": tg, "w": w,
                                 "variant": v, "seed": s, "starts": starts, "ladder": ladder,
                                 "double": double, "epochs": epochs, "lbfgs_iter": lbfgs_iter,
                                 "args": dict(args)})
    return jobs


def batch_jobs(batch: str, targets: Sequence[str] = PILOT_TARGETS) -> List[Dict[str, object]]:
    ladder, double, init, _, _, _ = BATCHES[batch]
    jobs = plan("pilot", ladder, double, targets, dict(FLOOR_ARGS, init=init))
    if batch == "L3-equiv":                 # ladder 3 = ladder 2 on width 5: the w = 5 rows of L2
        jobs = [j for j in jobs if j["w"] == 5]
    return jobs


# -- r3 pilot (former run_tml3_edges.py --mode pilot; superseded by r6, kept as stored raw) ----------------
R3_EPOCHS, R3_EXT = 5000, 10000


def r3_plan(mode: str = "pilot") -> List[Dict[str, object]]:
    if mode == "pilot":
        tgs, ws, seeds = ("sep2d_harm3",), ((2, 2, 1),), (1, 2)
    else:
        tgs, ws, seeds = tuple(TARGETS), ((2, 2, 1), (2, 5, 1)), tuple(range(1, 11))
    return [{"id": f"{tg}|{'-'.join(map(str, w))}|{v}|{s}", "target": tg, "widths": list(w),
             "variant": v, "seed": s} for tg in tgs for w in ws for v in VARIANTS for s in seeds]


def _r3_train(model, data, seed: int, cap: int, extend_to: Optional[int], check_every: int,
              tols: Sequence[float]) -> Dict[str, object]:
    """Training of the r3 pilot (the former gk_harness.train_tol of commit 5e4e261, verbatim): Adam lr 1e-2,
    full batch, no stop rule, REPORTED POINT = LAST EPOCH (the min-train checkpoint came later, a703981);
    ``epochs_to`` = first check with TEST RMSE <= tol (diagnostic only: it selects nothing)."""
    x_tr, y_tr, x_te, y_te = data
    model.reset_parameters(torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    last = extend_to if (extend_to and extend_to > cap) else cap
    ep_to = {f"{t:g}": None for t in tols}
    ep_ext = {f"{t:g}": None for t in tols}
    diverged, stopped_at, rmse_cap = False, last, None
    t0 = time.perf_counter()
    for ep in range(1, last + 1):
        opt.zero_grad(set_to_none=True)
        loss = ((model(x_tr).squeeze(-1) - y_tr) ** 2).mean()
        loss.backward()
        opt.step()
        if ep % check_every == 0 or ep == last:
            e = _rmse(model, x_te, y_te)
            if not math.isfinite(e):
                diverged, stopped_at = True, ep
                break
            for t in tols:
                k = f"{t:g}"
                if e <= t:
                    if ep <= cap and ep_to[k] is None:
                        ep_to[k] = ep
                    elif ep > cap and ep_to[k] is None and ep_ext[k] is None:
                        ep_ext[k] = ep
            if ep == cap:
                rmse_cap = e
    return {"seed": seed, "epochs_to": ep_to, "epochs_to_ext": ep_ext, "stopped_at": stopped_at,
            "cap": cap, "extend_to": extend_to, "diverged": diverged, "seconds": time.perf_counter() - t0,
            "rmse_test": _rmse(model, x_te, y_te), "rmse_train": _rmse(model, x_tr, y_tr),
            "rmse_test_at_cap": rmse_cap}


def r3_worker(job: Dict[str, Any]) -> Dict[str, object]:
    """n = 10 on all edges, 5000 epochs (+ doubling to 10000 on seeds 1-2), edges at the last epoch."""
    from . import model_for
    own, fam, s_star = TARGETS[job["target"]]
    v = job["variant"]
    shape = s_star if v == fam else None
    data = data_tuple(target(job["target"]))
    m = model_for(v, list(job["widths"]), 10, shape)
    ext = R3_EXT if job["seed"] in (1, 2) else None
    out = _r3_train(m, data, job["seed"], R3_EPOCHS, ext, 250, (1e-2, 1e-4))
    with torch.no_grad():
        G = m.layer_edge_functions(0, TP)
    e = edge_record(G, own)
    out.update({"edges": e["edges"], "pi": e["pi"], "n_significant": e["n_significant"], "shape": shape,
                "learned_1e-2": out["rmse_test"] <= 1e-2})
    return out

# -- protocol of the task synthetic-jobs -------------------------------------------------------------------
@protocol
class TML3(Protocol):
    """T-ML-3 r6 pilot (task_params.targets: the pilot targets by default): E_floor rows and the ladder
    batches of BATCHES.  T-ML-3-rest uses the same protocol on its own targets and raw files."""
    name = "tml3"

    def _targets(self, tp):
        return tuple(tp.get("targets") or PILOT_TARGETS)

    def nodes(self, tp):
        tgs = self._targets(tp)
        out = [_node("floor", {"id": f"floor|{tg}|{v}", "target": tg, "variant": v, "part": "floor"},
                     v, tg, 0) for tg in tgs for v in VARIANTS]
        for b in BATCHES:
            out += [_node(b, j) for j in batch_jobs(b, tgs)]
        if "r3-pilot" in (tp.get("legacy_raw") or {}) or tp.get("r3_pilot"):
            out += [_node("r3-pilot", j) for j in r3_plan("pilot")]
        return out

    def run(self, node, tp):
        job = node["job"]
        if job.get("part") == "floor":
            return floor_rmse(job["target"], job["variant"])
        if node["batch"] == "r3-pilot":
            return r3_worker(job)
        _, _, _, fix, keys, _ = BATCHES[node["batch"]]
        return worker(job, lbfgs_fix=fix, keys=keys)

    def legacy(self, tp, root):
        raw = tp.get("legacy_raw") or {}
        out = []
        if "floor" in raw:
            with open(_path(root, raw["floor"]), encoding="utf-8") as fh:
                F = json.load(fh)
            for r in F["rows"]:
                job = {"id": f"floor|{r['target']}|{r['variant']}", "target": r["target"],
                       "variant": r["variant"], "part": "floor"}
                out.append((_node("floor", job, r["variant"], r["target"], 0), r))
        for b in tuple(BATCHES) + ("r3-pilot",):
            if b in raw:
                for row in _read_jsonl(_path(root, raw[b])):
                    out.append((_node(b, row["job"]), row.get("result") or {}))
        return out


# =================================================================================================
#  Analysis kind ``tml3-ladder`` (former analyse_ladder.py, verbatim)
# =================================================================================================
TAB_HEADER = "<!-- GENERATED by minimal_kan_bench (suite synthetic_tml, protocol tml3, mkbench analyse) -->"


def _ladder_rows(rows):
    out = []
    for r in rows:
        if r.get("error"):
            out.append({"id": r["id"], "error": r["error"]})
            continue
        tg, arch, v, s, tag = r["id"].split("|")
        res = r["result"]
        out.append({"target": tg, "arch": arch, "variant": v, "seed": int(s), "tag": tag,
                    "learned": bool(res["learned"]), "diverged": bool(res["diverged"]),
                    "rmse_train": res["rmse_train"], "rmse_test": res["rmse_test"], "clip": res["clip_train"]})
    return out


def ladder_admission(rows, floor_rows) -> Dict[str, Any]:
    """Admission per target at one ladder stage: >= 80 % of its runs learned AND no cell 'not training'
    (0 learned of the pilot's 2); pairs excluded by E_floor are dropped from admission."""
    EXCL = {(r["target"], r["variant"]) for r in floor_rows if r["excluded_from_admission"]}
    EF = {(r["target"], r["variant"]): r["E_floor_221"] for r in floor_rows}
    ok = [r for r in _ladder_rows(rows) if "error" not in r]
    by_t = defaultdict(list)
    for r in ok:
        by_t[r["target"]].append(r)
    out = {}
    for tg, rs in by_t.items():
        adm_rs = [r for r in rs if (tg, r["variant"]) not in EXCL]
        cells = defaultdict(list)
        for r in adm_rs:
            cells[(r["arch"], r["variant"])].append(r)
        not_training = sorted(k for k, c in cells.items() if not any(x["learned"] for x in c))
        n_l = sum(r["learned"] for r in adm_rs)
        frac = n_l / len(adm_rs) if adm_rs else 0.0
        admitted = frac >= 0.8 and not not_training
        out[tg] = {"learned": n_l, "n": len(adm_rs), "frac": frac, "admitted": admitted,
                   "not_training_cells": len(not_training), "cells": len(cells),
                   "per_cell": {f"{a}|{v}": {"learned": sum(x["learned"] for x in c), "n": len(c),
                                            "train_med": st.median(x["rmse_train"] for x in c),
                                            "test_med": st.median(x["rmse_test"] for x in c),
                                            "E_floor": EF.get((tg, v))}
                                for (a, v), c in sorted(cells.items())}}
    return out


def analyse_tml3(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    """analysis.yaml kind ``tml3-ladder``: spec ``stages`` {key in ladder-analysis.json: batch} -> the former
    raw/ladder-analysis.json (key ``analysis``) + E_floor table + admitted-target counts."""
    from . import records_by_batch
    b = records_by_batch(records)
    floor = [r["result"] for r in b.get("floor", [])]
    stages = spec.get("stages") or {}
    a = {key: ladder_admission(b.get(batch, []), floor) for key, batch in stages.items()}
    a = jsonable(a)
    summary = [f"{k}: admitted {sum(v['admitted'] for v in s.values())}/{len(s)} targets "
               f"(rule: >= 2 for H3)" for k, s in a.items()]
    return {"kind": "tml3-ladder", "n_records": len(records), "analysis": a,
            "floor": [{k: r[k] for k in ("target", "variant", "E_floor_221", "excluded_from_admission")}
                      for r in floor], "summary": summary}


def _fe(x) -> str:
    return "nan" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.2e}"


def tables_tml3(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    L = [TAB_HEADER, "", "| stage | target | learned | admitted | 'not training' cells |", "|---|---|---|---|---|"]
    for k, s in res["analysis"].items():
        for tg, v in s.items():
            L.append(f"| {k} | {tg} | {v['learned']}/{v['n']} ({100 * v['frac']:.0f} %) | {v['admitted']} | "
                     f"{v['not_training_cells']}/{v['cells']} |")
    L += ["", "| stage | target | arch | variant | learned | train med | test med | E_floor |",
          "|---|---|---|---|---|---|---|---|"]
    for k, s in res["analysis"].items():
        for tg, v in s.items():
            for c, x in v["per_cell"].items():
                a, var = c.split("|")
                L.append(f"| {k} | {tg} | {a} | {var} | {x['learned']}/{x['n']} | {_fe(x['train_med'])} | "
                         f"{_fe(x['test_med'])} | {_fe(x['E_floor'])} |")
    F = [TAB_HEADER, "", "| target | variant | E_floor [2,2,1] | excluded (> 3e-4) |", "|---|---|---|---|"]
    F += [f"| {r['target']} | {r['variant']} | {_fe(r['E_floor_221'])} | {r['excluded_from_admission']} |"
          for r in res["floor"]]
    return {"ladder.md": "\n".join(L) + "\n", "floor.md": "\n".join(F) + "\n"}


def _register() -> None:
    from ...analysis import register_analysis
    register_analysis("tml3-ladder", analyse_tml3, tables_tml3)


_register()
