# -*- coding: utf-8 -*-
"""Shared harness of the synthetic protocols T-ML-3, T-ML-4, T-ML-6, T-ML-8 (grant-kan).

Variants (protocols' "7 variants"): B, T, H, EP, ET (minimal splines, n + 2
coefficients per edge), control Chebyshev (n + 2 coefficients) and control cubic
B-splines (n + 3 coefficients, rule 11 -- stated explicitly in every report).

Conventions fixed here and quoted in the pilot reports:
* EP = (1, e^{-pt}, e^{-qt}) with s = (p, q) is BasisConfig('EP', l1=-q, l2=-p)
  (roots lambda1 < lambda2, as in paper M); reference s* = (1, 3).
* ET = (1, e^{-mu t}cos gamma t, e^{-mu t}sin gamma t), s = (mu, gamma); reference (1, 1.4).
* H_kappa = H(p = q = kappa) with shift=True (shift-invariant member only).
* inputs are uniform on [-1, 1]^d (targets are defined on [-1, 1]^d), float64.
* residual branch w^r = 0 (use_base=False) unless stated.
"""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))

from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis  # noqa: E402
from minimal_kan.core.kan_model import MinimalSplineKAN                               # noqa: E402
from minimal_kan.core.competing_bases import StructuredKAN                            # noqa: E402
from minimal_kan.bench.baseline_kan import BSplineKAN                                  # noqa: E402

F64 = torch.float64
SPLINE_FAMILIES = ("B", "T", "H", "EP", "ET")
CONTROLS = ("cheb", "cubicB")
VARIANTS = SPLINE_FAMILIES + CONTROLS
REFERENCE = {"T": {"gamma": 3.0}, "H": {"kappa": 3.0}, "EP": {"p": 1.0, "q": 3.0},
             "ET": {"mu": 1.0, "gamma": 1.4}}


def basis_config(family: str, n: int, shape: Optional[Dict[str, float]] = None,
                 a: float = -1.0, b: float = 1.0) -> BasisConfig:
    """BasisConfig of a minimal-spline family with shape s (reference values if None)."""
    s = dict(REFERENCE.get(family, {}))
    if shape:
        s.update(shape)
    if family == "B":
        return BasisConfig("B", n, a, b)
    if family == "T":
        return BasisConfig("T", n, a, b, gamma=s["gamma"])
    if family == "H":
        k = s["kappa"]
        return BasisConfig("H", n, a, b, p=k, q=k, shift=True)
    if family == "EP":
        return BasisConfig("EP", n, a, b, l1=-s["q"], l2=-s["p"])
    if family == "ET":
        return BasisConfig("ET", n, a, b, mu=s["mu"], gamma=s["gamma"])
    raise ValueError(family)


def lam_h(family: str, n: int, shape: Optional[Dict[str, float]] = None,
          a: float = -1.0, b: float = 1.0) -> float:
    """max |lambda| h of the configuration (area condition |lambda|h <= 2, P-2)."""
    if family == "B":
        return 0.0
    s = dict(REFERENCE[family])
    if shape:
        s.update(shape)
    h = (b - a) / n
    lam = {"T": s.get("gamma", 0.0), "H": s.get("kappa", 0.0),
           "EP": max(abs(s.get("p", 0.0)), abs(s.get("q", 0.0))),
           "ET": math.hypot(s.get("mu", 0.0), s.get("gamma", 0.0))}[family]
    return lam * h


def build_model(variant: str, widths: Sequence[int], n: int,
                shape: Optional[Dict[str, float]] = None) -> torch.nn.Module:
    """Network of the given variant; all edges share one configuration."""
    if variant in SPLINE_FAMILIES:
        return MinimalSplineKAN(widths, basis_config(variant, n, shape), use_base=False)
    if variant == "cheb":
        return StructuredKAN(widths, "chebyshev", n_basis=n + 2, use_base=False)
    if variant == "cubicB":
        return BSplineKAN(widths, grid_size=n, order=3, use_base=False)
    raise ValueError(variant)


def n_coef_per_edge(variant: str, n: int) -> int:
    return n + 3 if variant == "cubicB" else n + 2


def edge_functions(model: torch.nn.Module, layer: int, t: Tensor) -> Tensor:
    """(T, N_out, N_in) values of the edges of one layer, for every variant."""
    if hasattr(model, "layer_edge_functions"):
        return model.layer_edge_functions(layer, t)
    lay = model.layers[layer]                      # BSplineKAN
    return torch.einsum("ti,qpi->tqp", lay.basis(t[:, None])[:, 0, :], lay.coef)


def make_data(target, n_train: int = 1000, n_test: int = 2000,
              data_seed: int = 20261001) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Uniform samples on [-1, 1]^d; depends only on data_seed (rule 14)."""
    g = torch.Generator().manual_seed(data_seed)
    x_tr = torch.rand(n_train, target.d, generator=g, dtype=F64) * 2 - 1
    x_te = torch.rand(n_test, target.d, generator=g, dtype=F64) * 2 - 1
    return x_tr, target(x_tr), x_te, target(x_te)


# ==========================================================================
#  Training with a tolerance stop and the doubling check (rules 12, 16)
# ==========================================================================

def _rmse(model, x, y) -> float:
    with torch.no_grad():
        return float(torch.sqrt(((model(x).squeeze(-1) - y) ** 2).mean()))


def train_tol(model, data, seed: int, lr: float = 1e-2, cap: int = 20000,
              extend_to: Optional[int] = None, check_every: int = 50,
              tols: Sequence[float] = (1e-12,), stop_tol: Optional[float] = 1e-12,
              metric: str = "test", slices: Sequence[int] = ()) -> Dict[str, object]:
    """Adam, full batch, float64; init from a dedicated generator (rule 13).

    Every `check_every` epochs the `metric` RMSE (test by default) and the
    training RMSE are recorded; epochs_to[tol] = first checked epoch with
    metric RMSE <= tol (None if never).  Training stops at `stop_tol` or at
    `cap`; if `extend_to` > cap the run continues to `extend_to` (doubling
    check) and epochs_to_ext records the tolerances first reached after the cap.
    NaN/inf => diverged = True.

    Reported point (supervisor decision, round-log ML wave 1, stream S): the
    state with the minimal TRAINING RMSE over the checkpoints of the run.  It
    uses no test information and is the same rule for every variant.  On return
    the model holds that state; `rmse_test` / `rmse_train` refer to it,
    `best_epoch` is its checkpoint, and `*_final` are the values at the last
    epoch.  For every k in `slices` (and for `cap`), `best_upto[k]` is the
    minimal-training-RMSE state among checkpoints <= k ("best up to epoch k").

    WARNING: with the default ``metric="test"`` the stop at ``stop_tol`` and
    ``epochs_to`` use the TEST RMSE, so the set of checkpoints over which the
    reported point is chosen depends on test data.  The default is kept because
    the published T-ML-8 runs used it (118 of 460 full runs and 62 of 280
    controls stopped by test RMSE <= 1e-12; T-ML-8/raw/analysis.json,
    ``deviations.note_stop``: no cell median changes, max rel. 4.4e-10,
    verdicts unaffected).  New protocols should pass ``metric="train"``.
    """
    x_tr, y_tr, x_te, y_te = data
    model.reset_parameters(torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    last = extend_to if (extend_to and extend_to > cap) else cap
    ep_to: Dict[str, Optional[int]] = {f"{t:g}": None for t in tols}
    ep_ext: Dict[str, Optional[int]] = {f"{t:g}": None for t in tols}
    curve: List[Tuple[int, float, float]] = []
    marks = sorted({int(k) for k in slices} | {int(cap)})
    best_upto: Dict[str, Optional[Dict[str, float]]] = {str(k): None for k in marks}
    best = {"train": float("inf"), "test": float("nan"), "epoch": 0}
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    diverged, stopped_at, rmse_cap = False, last, None
    t0 = time.perf_counter()
    for ep in range(1, last + 1):
        opt.zero_grad(set_to_none=True)
        loss = ((model(x_tr).squeeze(-1) - y_tr) ** 2).mean()
        loss.backward()
        opt.step()
        if ep % check_every == 0 or ep == last:
            e_tr = _rmse(model, x_tr, y_tr)
            e_te = _rmse(model, x_te, y_te)
            e = e_te if metric == "test" else e_tr
            if not (math.isfinite(e) and math.isfinite(e_tr)):
                diverged, stopped_at = True, ep
                break
            curve.append((ep, e, e_tr))
            if e_tr < best["train"]:
                best = {"train": e_tr, "test": e_te, "epoch": ep}
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            for k in marks:
                if ep <= k:
                    best_upto[str(k)] = {"rmse_train": best["train"], "rmse_test": best["test"],
                                         "epoch": best["epoch"]}
            for t in tols:
                kk = f"{t:g}"
                if e <= t:
                    if ep <= cap and ep_to[kk] is None:
                        ep_to[kk] = ep
                    elif ep > cap and ep_to[kk] is None and ep_ext[kk] is None:
                        ep_ext[kk] = ep
            if ep == cap:
                rmse_cap = e
            if stop_tol is not None and e <= stop_tol:
                stopped_at = ep
                if rmse_cap is None:
                    rmse_cap = e
                break
    secs = time.perf_counter() - t0
    rmse_test_final, rmse_train_final = _rmse(model, x_te, y_te), _rmse(model, x_tr, y_tr)
    if best["epoch"] > 0:
        model.load_state_dict(best_state)
    return {"seed": seed, "epochs_to": ep_to, "epochs_to_ext": ep_ext, "stopped_at": stopped_at,
            "cap": cap, "extend_to": extend_to, "diverged": diverged, "seconds": secs,
            "report_point": "min_train_rmse_checkpoint", "best_epoch": best["epoch"],
            "rmse_test": _rmse(model, x_te, y_te), "rmse_train": _rmse(model, x_tr, y_tr),
            "rmse_test_final": rmse_test_final, "rmse_train_final": rmse_train_final,
            "best_upto": best_upto, "rmse_test_at_cap": rmse_cap,
            "curve": curve[:: max(1, len(curve) // 40)]}


# ==========================================================================
#  Direct least squares (ceiling, rule: "МНК — none")
# ==========================================================================

def edge_features(model, t: Tensor) -> Tensor:
    """Design matrix (T, m) of the single first-layer basis at points t (T,)."""
    lay = model.layers[0]
    if isinstance(model, MinimalSplineKAN):
        return lay.basis.basis(t)
    if isinstance(model, StructuredKAN):
        return lay.basis(t)
    return lay.basis(t[:, None])[:, 0, :]


def lsq_one_layer(model, x: Tensor, y: Tensor) -> Tensor:
    """Least-squares coefficients of an L = 1 network [d, 1]; sets model.coef in place.

    For d >= 2 the design is the concatenation of the per-coordinate bases
    (the common constant makes it rank deficient; gelsd returns the minimal-norm
    solution, which does not change the fitted function).
    """
    d = x.shape[1]
    cols = [edge_features(model, x[:, p]) for p in range(d)]
    A = torch.cat(cols, dim=1)
    sol = torch.linalg.lstsq(A, y[:, None], driver="gelsd").solution[:, 0]
    m = cols[0].shape[1]
    with torch.no_grad():
        model.layers[0].coef.copy_(sol.reshape(1, d, m))
    return sol


# ==========================================================================
#  Timing (replicate_kind: timing; rule 6) -- run outside the parallel batch
# ==========================================================================

def time_per_epoch(factories: Dict[str, object], data, reps: int = 40, warmup: int = 20,
                   block: int = 100, lr: float = 1e-2) -> Dict[str, List[float]]:
    """Per-epoch seconds, `reps` independent replicates per factory, cyclic order.

    Models and optimizers are created anew in each replicate; `warmup` epochs are
    discarded; the order of the factories is cyclically shifted by the replicate
    number (port of M1 from run_e14_timing.py).  torch threads must be set to 1
    by the caller.
    """
    x, y = data[0], data[1]
    names = list(factories)
    out: Dict[str, List[float]] = {k: [] for k in names}
    for r in range(reps):
        order = names[r % len(names):] + names[: r % len(names)]
        models = {k: factories[k]() for k in order}
        opts = {k: torch.optim.Adam(models[k].parameters(), lr=lr) for k in order}

        def run(k, m):
            for _ in range(m):
                opts[k].zero_grad(set_to_none=True)
                ((models[k](x).squeeze(-1) - y) ** 2).mean().backward()
                opts[k].step()
        for k in order:
            run(k, warmup)
        for k in order:
            t0 = time.perf_counter()
            run(k, block)
            out[k].append((time.perf_counter() - t0) / block)
    return out


# ==========================================================================
#  Statistics (README, «Правило исходов»)
# ==========================================================================

def sign_test(diffs: Sequence[float]) -> Dict[str, float]:
    """Two-sided sign test on paired values (zeros dropped)."""
    v = [float(t) for t in diffs if t != 0 and math.isfinite(t)]
    n = len(v)
    pos = sum(1 for t in v if t > 0)
    if n == 0:
        return {"pos": 0, "n": 0, "p": float("nan")}
    k = min(pos, n - pos)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)
    return {"pos": pos, "n": n, "p": p}


def median_ci_sign(vals: Sequence[float], level: float = 0.95) -> Dict[str, float]:
    """Median and distribution-free CI by order statistics (sign method)."""
    v = sorted(float(t) for t in vals if math.isfinite(t))
    n = len(v)
    if n == 0:
        return {"median": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0,
                "coverage": float("nan")}
    med = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
    best = None
    for j in range(0, n // 2):
        cov = 1.0 - 2.0 * sum(math.comb(n, i) for i in range(j + 1)) / 2.0 ** n
        if cov >= level:
            best = (j, cov)
    if best is None:
        return {"median": med, "lo": v[0], "hi": v[-1], "n": n,
                "coverage": 1.0 - 2.0 / 2.0 ** n, "note": "n too small for level"}
    j, cov = best
    return {"median": med, "lo": v[j], "hi": v[n - 1 - j], "n": n, "coverage": cov}


def min_wins_sign_test(n: int, alpha: float = 0.05) -> Optional[int]:
    """Smallest number of wins k out of n non-tied cells with two-sided sign-test p < alpha.

    Power note for the outcome rule below: with n = 12 cells a "win" needs k >= 10,
    with n = 6 it needs k = 6, and for n <= 5 no result can reach p < 0.05 (returns
    None).  Choose the number of cells of a new protocol from this before the run.
    """
    for k in range(n // 2 + 1, n + 1):
        if sign_test([1.0] * k + [-1.0] * (n - k))["p"] < alpha:
            return k
    return None


def prob_superiority(ratios: Sequence[float]) -> float:
    """Share of cells with r = E_rival / E_ours > 1 (ties count 1/2): an estimate of P(ours better).

    Supplementary statistic (Bouthillier et al.); it does not enter `outcome`."""
    v = [float(r) for r in ratios if math.isfinite(r) and r > 0]
    if not v:
        return float("nan")
    return (sum(1.0 for r in v if r > 1) + 0.5 * sum(1.0 for r in v if r == 1)) / len(v)


def outcome(ratios: Sequence[float], band: Tuple[float, float] = (0.8, 1.25)) -> Dict[str, object]:
    """Unified outcome rule: r = E_rival / E_ours per cell (cell = median over seeds).

    The decision rule is the one of the published protocols and is not changed.
    For new protocols report alongside it `min_wins_sign_test(n)` (power of the
    sign test at the planned number of cells) and `prob_superiority(ratios)`."""
    st = sign_test([math.log(r) for r in ratios if r > 0])
    ci = median_ci_sign(ratios)
    if st["n"] and st["p"] < 0.05:
        verdict = "win" if st["pos"] > st["n"] - st["pos"] else "loss"
    elif ci["n"] and band[0] <= ci["lo"] and ci["hi"] <= band[1]:
        verdict = "equivalence"
    else:
        verdict = "difference not established"
    return {"verdict": verdict, "sign": st, "median_ci": ci}


# ==========================================================================
#  Provenance and output
# ==========================================================================

def provenance() -> Dict[str, object]:
    def git(*a):
        try:
            return subprocess.check_output(["git", "-C", _ROOT, *a], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unavailable"
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(git("status", "--porcelain")), "python": platform.python_version(),
            "torch": torch.__version__, "platform": platform.platform(),
            "machine": platform.machine(), "torch_threads": torch.get_num_threads(),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def write_json(path: str, obj: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)
