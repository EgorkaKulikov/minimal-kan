#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-ML-3, protocol r6 (T-ML-3-p5.md + T-ML-3-p6.md + T-ML-3-p6b.md): the trained setup.

Separate module on purpose: experiments/grant_kan/common/* and T-ML-3/run_tml3_edges.py
(r3) are left untouched (common/* is imported by the running full T-ML-8).

Setup (identical for every variant and control):
* network [2, w, 1], w in {2, 5}; FIRST layer = the varied family (B, T, H, EP, ET on
  [-1, 1], n1 = 20; controls Chebyshev n1 + 2, cubic B grid n1 -> n1 + 3, rule 11);
  SECOND layer always quadratic B (minimal spline, family 'B'), n2 = 20 on [-3, 3]
  (--second-layer B --n2 20 --domain2 3);
* init (B1, rule 13): every coefficient of both layers ~ N(0, sigma_c^2), sigma_c = 0.3,
  drawn from torch.Generator(seed) layer by layer; no projection through the basis;
* init --init random-scaled (decision of the author 2026-10-21, rule-conflicts 2026-10-21,
  variant (b)): the SAME normalised draws xi ~ N(0, 1) as above, first-layer coefficients
  c = sigma_phi * xi with sigma_phi = sigma_0 / s_phi, s_phi = sqrt(mean_x sum_j w_j(x)^2)
  over 2001 uniform points of [-1, 1], sigma_0 = 0.3 * s_B (B is unchanged); a single
  scalar per family, no fit of coefficients to any function; second layer (always B)
  unchanged (sigma_c = 0.3);
* schedule: Adam, lr 1e-2 -> 1e-4 cosine over E = 20000 epochs, full batch, float64,
  then LBFGS (strong Wolfe, history 50) up to 500 iterations started from the best
  Adam state; the training loss is checked at EVERY Adam epoch and EVERY LBFGS
  evaluation; reported point = minimal training RMSE (P-A, README-p5/p6);
* learned: RMSE_test <= 1e-3 at the reported point and second-layer clip share <= 1 %
  on the training inputs;
* pi and pi_init: the r3 edge measure (run_tml3_edges.edge_scores) on the first layer at
  the reported point and at the initial point;
* ladder L1 / L2 (best of 3 starts s, s+100, s+200 by training RMSE) / L3 (width 5 only);
* --double-check: seeds 1-2, 40000 epochs (cosine over 40000) + LBFGS 1000 (M5, rule 12);
* floor_rmse: E_floor of T-ML-3-p6 M4 (first layer = least squares of a*f_p normalised to
  sup 1, second layer = least squares on the training data; min over a in {0.5, 1, 1.5}
  with |hidden| <= domain2; for [2,5,1] the [2,2,1] value is reported as an upper bound).

Usage: --mode floor | pilot | plan | full [--ladder 1|2|3] [--double-check] [--nproc 2]
Raw:   raw/p6-<mode>[-L<k>][-double].jsonl, raw/p6-floor.json, raw/p6-<mode>-meta.json
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "common"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402
from torch import nn  # noqa: E402

import gk_harness as H  # noqa: E402
import gk_targets as T  # noqa: E402
from gk_runner import run_jobs  # noqa: E402
import run_tml3_edges as R3  # noqa: E402  (r3 measure D, edge_scores, TARGETS, FOREIGN)
from minimal_kan.core.minimal_spline_basis import BasisConfig  # noqa: E402
from minimal_kan.core.kan_layer import MinimalSplineKANLayer  # noqa: E402
from minimal_kan.core.competing_bases import StructuredKANLayer  # noqa: E402
from minimal_kan.bench.baseline_kan import BSplineKANLayer  # noqa: E402

F64 = torch.float64
SIGMA_C = 0.3
INIT_MODES = ("random", "random-scaled")
N_SCALE_PTS = 2001
SCALES = (0.5, 1.0, 1.5)
FLOOR_EXCL = 3e-4
LEARN_TOL, CLIP_TOL = 1e-3, 0.01
PILOT_TARGETS = ("sep2d_harm3", "comp2d_harm", "sep2d_et")
WIDTH_HID = (2, 5)


class TwoLayerKAN(nn.Module):
    """[2, w, 1]: first layer of the varied family on [-1, 1], second layer B on [-dom, dom]."""

    def __init__(self, variant: str, w: int, n1: int = 20, n2: int = 20, dom: float = 3.0,
                 shape: Optional[Dict[str, float]] = None):
        super().__init__()
        self.variant, self.w, self.n1, self.n2, self.dom = variant, int(w), n1, n2, float(dom)
        if variant in H.SPLINE_FAMILIES:
            l0 = MinimalSplineKANLayer(2, w, H.basis_config(variant, n1, shape), use_base=False)
        elif variant == "cheb":
            l0 = StructuredKANLayer(2, w, "chebyshev", n1 + 2, -1.0, 1.0, use_base=False)
        elif variant == "cubicB":
            l0 = BSplineKANLayer(2, w, grid_size=n1, order=3, a=-1.0, b=1.0, use_base=False)
        else:
            raise ValueError(variant)
        l1 = MinimalSplineKANLayer(w, 1, BasisConfig("B", n2, -dom, dom), use_base=False)
        self.layers = nn.ModuleList([l0, l1])

    def hidden(self, x):
        return self.layers[0](x)

    def forward(self, x):
        return self.layers[1](self.layers[0](x))

    def init_random(self, seed: int, sigma: float = SIGMA_C, mode: str = "random") -> None:
        """B1 / rule 13: the same normalised draws xi ~ N(0, 1) for every variant.

        mode 'random': every coefficient = sigma * xi (same law for all variants).
        mode 'random-scaled' (variant (b)): first layer = sigma_phi * xi with
        sigma_phi = first_layer_sigma(variant); second layer = sigma * xi.
        """
        if mode not in INIT_MODES:
            raise ValueError(mode)
        g = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for k, lay in enumerate(self.layers):
                lay.coef.normal_(0.0, 1.0, generator=g)
                sc = first_layer_sigma(self.variant, self.n1, sigma) if (k == 0 and mode == "random-scaled") else sigma
                lay.coef.mul_(sc)

    def features0(self, t):
        """(T, m0) first-layer basis at points t (T,)."""
        lay = self.layers[0]
        if isinstance(lay, MinimalSplineKANLayer):
            return lay.basis.basis(t)
        if isinstance(lay, StructuredKANLayer):
            return lay.basis(t)
        return lay.basis(t[:, None])[:, 0, :]

    def features1(self, z):
        return self.layers[1].basis.basis(z)

    def edges0(self, t):
        """(T, w, 2) first-layer edge functions."""
        return torch.einsum("ti,qpi->tqp", self.features0(t), self.layers[0].coef)


_SCALE_CACHE: Dict[Tuple[str, int], float] = {}


def basis_size(variant: str, n1: int = 20) -> float:
    """s_phi = sqrt(mean_x sum_j w_j(x)^2) over N_SCALE_PTS uniform points of [-1, 1].

    For independent coefficients c_j ~ N(0, sigma^2) the initial edge function g = sum c_j w_j
    has mean-square amplitude sigma^2 * mean_x sum_j w_j(x)^2 = (sigma * s_phi)^2.
    Uses the family with its default shape (the varied variant at init).
    """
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
    """RMS over x in [-1,1] and over first-layer edges of the current edge functions."""
    t = torch.linspace(-1.0, 1.0, npts, dtype=F64)
    with torch.no_grad():
        e = model.edges0(t)
    return float(torch.sqrt((e ** 2).mean()))


def clip_share(model: TwoLayerKAN, x) -> float:
    with torch.no_grad():
        z = model.hidden(x)
        return float((z.abs() > model.dom).sum().item()) / z.numel()


def pi_of(model: TwoLayerKAN, own: Sequence[str]) -> Dict[str, object]:
    with torch.no_grad():
        G = model.edges0(R3.TP)
    edges = []
    for q in range(G.shape[1]):
        for p in range(G.shape[2]):
            g = G[:, q, p]
            amp = float((g - g.mean()).abs().max())
            sig = amp > 1e-3
            d_own, d_for, nm = R3.edge_scores(g, own[p]) if sig else (float("nan"),) * 2 + (None,)
            edges.append({"q": q, "p": p, "amp": amp, "significant": sig, "D_own": d_own,
                          "D_for": d_for, "nearest_foreign": nm,
                          "own_closer": bool(sig and d_own <= 0.1 * d_for)})
    sig = [e for e in edges if e["significant"]]
    pi = (sum(e["own_closer"] for e in sig) / len(sig)) if sig else float("nan")
    return {"pi": pi, "n_significant": len(sig), "edges": edges}


# ==========================================================================
#  Training: Adam (cosine) + LBFGS, reported point = minimal training RMSE
# ==========================================================================

def _mse(model, x, y):
    return ((model(x).squeeze(-1) - y) ** 2).mean()


def _rmse(model, x, y) -> float:
    with torch.no_grad():
        return float(torch.sqrt(_mse(model, x, y)))


def make_lbfgs(params, max_iter: int) -> torch.optim.LBFGS:
    """LBFGS used after Adam (LBFGS-fix 2026-10-21): zero tolerances, see train_p6."""
    return torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=50,
                             line_search_fn="strong_wolfe", tolerance_grad=0.0,
                             tolerance_change=0.0)


def train_p6(model: TwoLayerKAN, data, seed: int, epochs: int = 20000, lbfgs_iter: int = 500,
             lr0: float = 1e-2, lr1: float = 1e-4, init_mode: str = "random") -> Dict[str, object]:
    """Adam cosine lr0 -> lr1 over `epochs`, then LBFGS from the best Adam state.

    The training loss is tracked at every Adam epoch (value before the step, i.e. of
    the current parameters) and at every LBFGS closure evaluation; the state with the
    minimal training RMSE is restored at the end.  No test information is used.
    """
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
        # LBFGS-fix (2026-10-21): absolute tolerances 1e-14 / 1e-16 stopped LBFGS after its
        # first evaluation whenever the best Adam state was stationary to ~1e-9 in the
        # gradient (g.d = -|g|^2 ~ 1e-18 > -tolerance_change).  Both tolerances are set to
        # zero so that LBFGS runs the same budget (max_iter) for every variant; it stops
        # earlier only if the line search returns a zero step.  The reported point is the
        # minimal training loss, so extra iterations cannot make the report worse.
        lb = make_lbfgs(model.parameters(), lbfgs_iter)

        def closure():
            nonlocal lbfgs_evals
            lb.zero_grad(set_to_none=True)
            l = _mse(model, x_tr, y_tr)
            lbfgs_evals += 1
            track(float(l.detach()), f"lbfgs:{lbfgs_evals}")
            l.backward()
            return l
        try:
            lb.step(closure)
        except RuntimeError as exc:  # recorded, the best state is kept
            curve.append(("lbfgs_error", str(exc)[:120]))
        st = lb.state[lb._params[0]]
        lbfgs_iters = int(st.get("n_iter", 0))
    secs = time.perf_counter() - t0
    model.load_state_dict(state)
    return {"seed": seed, "epochs": epochs, "lbfgs_iter": lbfgs_iter, "diverged": diverged,
            "report_point": "min_train_rmse", "best_at": best["where"],
            "rmse_train": _rmse(model, x_tr, y_tr), "rmse_test": _rmse(model, x_te, y_te),
            "rmse_train_adam_best": adam_best, "lbfgs_evals": lbfgs_evals, "lbfgs_iters": lbfgs_iters,
            "lbfgs_tol": "zero (LBFGS-fix 2026-10-21)",
            "seconds": secs, "seconds_adam": adam_secs, "curve": curve}


# ==========================================================================
#  E_floor (T-ML-3-p6, M4)
# ==========================================================================

def _own_fns(target: str):
    own = R3.TARGETS[target][0]
    out = []
    for nm in own:
        f = R3.FOREIGN[nm]
        s = float(f(R3.TP).abs().max())
        out.append(lambda t, f=f, s=s: f(t) / s)
    return own, out


def _is_comp(target: str) -> bool:
    return target.startswith("comp")


def floor_rmse(target: str, variant: str, n1: int = 20, n2: int = 20, dom: float = 3.0,
               scales: Sequence[float] = SCALES, data=None) -> Dict[str, object]:
    """E_floor of the pair (target, variant) for [2,2,1] (upper bound for [2,5,1]).

    First layer: least squares (2000 points of [-1, 1]) of a*u_p in the variant's
    basis, u_p = f_p / sup|f_p|; hidden units a(u_1 + u_2) and a(u_1 - u_2) for sep,
    a(u_1 + u_2) and 0 for comp.  Second layer: joint least squares of the target on
    the training data given the fixed hidden values.  Scales with |hidden| > dom on the
    training or test inputs are invalid.  E_floor = min test RMSE over valid scales.
    """
    fam, s_star = R3.TARGETS[target][1], R3.TARGETS[target][2]
    shape = s_star if variant == fam else None
    data = data if data is not None else H.make_data(T.get_target(target))
    x_tr, y_tr, x_te, y_te = data
    m = TwoLayerKAN(variant, 2, n1, n2, dom, shape)
    A0 = m.features0(R3.TP)
    _, us = _own_fns(target)
    cu = [torch.linalg.lstsq(A0, u(R3.TP)[:, None], driver="gelsd").solution[:, 0] for u in us]
    rows = []
    for a in scales:
        c = torch.zeros_like(m.layers[0].coef)
        c[0, 0], c[0, 1] = a * cu[0], a * cu[1]
        if not _is_comp(target):
            c[1, 0], c[1, 1] = a * cu[0], -a * cu[1]
        with torch.no_grad():
            m.layers[0].coef.copy_(c)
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
    return {"target": target, "variant": variant, "shape": shape, "scales": rows,
            "E_floor_221": e_floor, "E_floor_251_upper": e_floor,
            "excluded_from_admission": bool(not math.isfinite(e_floor) or e_floor > FLOOR_EXCL)}


# ==========================================================================
#  Jobs
# ==========================================================================

def one_start(target: str, variant: str, w: int, seed: int, epochs: int, lbfgs_iter: int,
              args: Dict[str, object]) -> Dict[str, object]:
    own, fam, s_star = R3.TARGETS[target]
    shape = s_star if variant == fam else None
    data = H.make_data(T.get_target(target))
    m = TwoLayerKAN(variant, w, int(args["n1"]), int(args["n2"]), float(args["domain2"]), shape)
    init_mode = str(args.get("init", "random"))
    m.init_random(seed, mode=init_mode)
    pi0 = pi_of(m, own)
    clip0 = clip_share(m, data[0])
    rms0 = init_rms(m)
    r = train_p6(m, data, seed, epochs, lbfgs_iter, init_mode=init_mode)
    pi1 = pi_of(m, own)
    clip1 = clip_share(m, data[0])
    r.update({"shape": shape, "pi": pi1["pi"], "n_significant": pi1["n_significant"],
              "edges": pi1["edges"], "pi_init": pi0["pi"], "n_significant_init": pi0["n_significant"],
              "clip_train_init": clip0, "clip_train": clip1, "init": init_mode,
              "rms_init": rms0, "s_phi": basis_size(variant, int(args["n1"])),
              "sigma_phi": (first_layer_sigma(variant, int(args["n1"])) if init_mode == "random-scaled"
                            else SIGMA_C),
              "learned": bool(r["rmse_test"] <= LEARN_TOL and clip1 <= CLIP_TOL and not r["diverged"])})
    return r


def worker(job):
    starts = job["starts"]
    runs = [one_start(job["target"], job["variant"], job["w"], s, job["epochs"], job["lbfgs_iter"],
                      job["args"]) for s in starts]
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
            for v in H.VARIANTS:
                for s in seeds:
                    starts = [s] if ladder == 1 else [s, s + 100, s + 200]
                    tag = f"L{ladder}" + ("-double" if double else "")
                    jobs.append({"id": f"{tg}|2-{w}-1|{v}|{s}|{tag}", "target": tg, "w": w,
                                 "variant": v, "seed": s, "starts": starts, "ladder": ladder,
                                 "double": double, "epochs": epochs, "lbfgs_iter": lbfgs_iter,
                                 "args": args})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("floor", "pilot", "plan", "full"), required=True)
    ap.add_argument("--second-layer", default="B", choices=("B",))
    ap.add_argument("--n1", type=int, default=20)
    ap.add_argument("--n2", type=int, default=20)
    ap.add_argument("--domain2", type=float, default=3.0)
    ap.add_argument("--init", default="random", choices=INIT_MODES)
    ap.add_argument("--sigma-c", type=float, default=SIGMA_C)
    ap.add_argument("--schedule", default="cosine-lbfgs", choices=("cosine-lbfgs",))
    ap.add_argument("--ladder", type=int, default=1, choices=(1, 2, 3))
    ap.add_argument("--double-check", action="store_true")
    ap.add_argument("--targets", default=None, help="comma list; default: pilot or all six")
    ap.add_argument("--nproc", type=int, default=2)
    a = ap.parse_args()
    if a.sigma_c != SIGMA_C:
        raise SystemExit("sigma_c is fixed by the protocol r6 (0.3)")
    raw = os.path.join(_HERE, "raw")
    targets = (a.targets.split(",") if a.targets else
               (PILOT_TARGETS if a.mode in ("pilot", "floor") else tuple(R3.TARGETS)))
    args = {"n1": a.n1, "n2": a.n2, "domain2": a.domain2, "second_layer": a.second_layer,
            "init": a.init, "sigma_c": a.sigma_c, "schedule": a.schedule}
    if a.mode in ("pilot", "full") or a.init == "random-scaled":
        print(f"init={a.init}", flush=True)
        for v in H.VARIANTS:
            sp = basis_size(v, a.n1)
            sg = first_layer_sigma(v, a.n1) if a.init == "random-scaled" else SIGMA_C
            print(f"  {v:7s} s_phi={sp:.4f} sigma_phi={sg:.4f} sigma*s_phi={sg*sp:.4f}", flush=True)
    if a.mode == "floor":
        rows = [floor_rmse(tg, v, a.n1, a.n2, a.domain2) for tg in targets for v in H.VARIANTS]
        H.write_json(os.path.join(raw, "p6-floor.json"),
                     {"protocol": "T-ML-3 r6 (M4)", "provenance": H.provenance(), "args": args,
                      "threshold": FLOOR_EXCL, "rows": rows})
        for r in rows:
            print(f"{r['target']:12s} {r['variant']:7s} E_floor={r['E_floor_221']:.3e} "
                  f"excluded={r['excluded_from_admission']}", flush=True)
        return
    mode = "pilot" if a.mode == "pilot" else "full"
    jobs = plan(mode, a.ladder, a.double_check, targets, args)
    if a.mode == "plan":
        print(len(jobs), "runs")
        return
    tag = (f"p6-{mode}-L{a.ladder}" + ("-double" if a.double_check else "")
           + ("-scaled" if a.init == "random-scaled" else ""))
    H.write_json(os.path.join(raw, f"{tag}-meta.json"),
                 {"protocol": "T-ML-3 r6", "mode": mode, "ladder": a.ladder,
                  "double_check": a.double_check, "provenance": H.provenance(), "args": args,
                  "n_jobs": len(jobs), "targets": list(targets), "variants": list(H.VARIANTS),
                  "learned": {"rmse_test_max": LEARN_TOL, "clip_train_max": CLIP_TOL},
                  "init_scales": {v: {"s_phi": basis_size(v, a.n1),
                                       "sigma_phi": (first_layer_sigma(v, a.n1)
                                                     if a.init == "random-scaled" else SIGMA_C)}
                                   for v in H.VARIANTS}})
    run_jobs(jobs, worker, os.path.join(raw, f"{tag}.jsonl"), a.nproc)


if __name__ == "__main__":
    main()
