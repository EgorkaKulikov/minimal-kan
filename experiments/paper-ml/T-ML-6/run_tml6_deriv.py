#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-ML-6 (protocol r3): derivatives of an edge.

Part S  : d_s g by eq:ds-omega [M] (src/shape_derivative.py) against central
          differences (eta in {1e-3, 1e-4, 1e-5}*|s|) and autograd, for T (gamma),
          H (kappa), EP (p, q) and ET (mu, gamma); n in {5, 20}, 25 points per
          interval, all j including the boundary ones.  Criterion (protocol r3,
          amended by the supervisor after the pilot, round-log ML wave 1): the
          reference is mpmath (tml6_mpref.py, dps = 50) on 3 points per interval;
          formula vs mpmath <= 1e-10 relative to max|d_s omega|; autograd vs
          mpmath <= 1e-10 (secondary); central differences min_eta <= 1e-8 kept.
          (The r3 bound autograd <= 1e-12 is not attainable in double at n = 20:
          both double paths lose ~1e-11, raw/diag-S-mpmath.json.)
Gate    : d_t g (basis deriv=1, prop:edge(iii)) against autograd <= 1e-10 on all
          families and n, boundary intervals reported separately.
Part D  : e' = ||g' - f'||_2 / ||f'||_inf on 2000 interior points of trained
          edges (L = 1, [1, 1], w^r = 0), 7 variants x 12 targets x n in {5,10,20,40}
          x seeds 1-5; stop at TRAINING RMSE 1e-12 (r6 M7 reading) or 20000 epochs (+ doubling to 40000
          on seeds 1, 2); least-squares ceiling and noise_floor separately.

Usage:  --mode pilot | plan | full.   Raw: raw/<mode>-S.json, raw/<mode>.jsonl, raw/<mode>-lsq.json
EP: s = (p, q) -> BasisConfig('EP', l1=-q, l2=-p); d/dp = -d/dl2, d/dq = -d/dl1.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "common"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

import gk_harness as H  # noqa: E402
import gk_targets as T  # noqa: E402
from gk_runner import run_jobs  # noqa: E402
from minimal_kan.core.minimal_spline_basis import MinimalSplineBasis  # noqa: E402
from minimal_kan.core.shape_derivative import dbasis_dshape  # noqa: E402
import tml6_mpref as MPR  # noqa: E402

F64 = torch.float64
CAP, EXT = 20000, 40000
DETUNE = (-0.35, -0.20, -0.05, 0.05, 0.20, 0.35)
TARGETS = ["f_T"] + [f"f_T{d:+.2f}" for d in DETUNE] + ["f_H", "f_EP", "f_ET", "runge", "mixed"]
NS = (5, 10, 20, 40)

# (family, BasisConfig kwargs, library name, sign, protocol name)
S_CASES = [("T", {"gamma": 3.0}, "gamma", 1.0, "gamma"),
           ("H", {"p": 3.0, "q": 3.0}, "kappa", 1.0, "kappa"),
           ("EP", {"l1": -3.0, "l2": -1.0}, "l2", -1.0, "p"),
           ("EP", {"l1": -3.0, "l2": -1.0}, "l1", -1.0, "q"),
           ("ET", {"mu": 1.0, "gamma": 1.4}, "mu", 1.0, "mu"),
           ("ET", {"mu": 1.0, "gamma": 1.4}, "gamma", 1.0, "gamma")]


def _cfg(fam, n, kw, trainable=False):
    from minimal_kan.core.minimal_spline_basis import BasisConfig
    k = dict(kw)
    if fam == "H":
        k["shift"] = True
    return BasisConfig(fam, n, trainable_shape=trainable, **k)


def _points(n):
    h = 2.0 / n
    loc = (torch.arange(25, dtype=F64) + 0.5) / 25
    return torch.cat([-1.0 + (k + loc) * h for k in range(n)])


TOL_MP = 1e-10


def _ref_points(n):
    """Indices into _points(n): 3 points per interval (first, middle, last of 25)."""
    return [k * 25 + j for k in range(n) for j in (0, 12, 24)]


def part_S():
    rows = []
    for fam, kw, lib, sign, pname in S_CASES:
        for n in (5, 20):
            t = _points(n)
            for d in (0, 1):
                B = MinimalSplineBasis(_cfg(fam, n, kw))
                D = dbasis_dshape(B, t, lib, d)
                s0 = kw["p"] if lib == "kappa" else kw[lib]
                fd_rel = {}
                for eta_rel in (1e-3, 1e-4, 1e-5):
                    eta = eta_rel * abs(s0)
                    up, dn = dict(kw), dict(kw)
                    if lib == "kappa":
                        up["p"] = up["q"] = s0 + eta
                        dn["p"] = dn["q"] = s0 - eta
                    else:
                        up[lib], dn[lib] = s0 + eta, s0 - eta
                    fd = (MinimalSplineBasis(_cfg(fam, n, up)).basis(t, d)
                          - MinimalSplineBasis(_cfg(fam, n, dn)).basis(t, d)) / (2 * eta)
                    fd_rel[f"{eta_rel:g}"] = float((D - fd).abs().max() / fd.abs().max())
                Bt = MinimalSplineBasis(_cfg(fam, n, kw, trainable=True))
                prm = [Bt.gen.p, Bt.gen.q] if lib == "kappa" else [getattr(Bt.gen, lib)]
                vals, idx = Bt.basis_sparse(t, d)
                J = torch.zeros(t.numel(), n + 2, dtype=F64)
                for c in range(3):
                    for i in range(t.numel()):
                        gs = torch.autograd.grad(vals[i, c], prm, retain_graph=True)
                        J[i, idx[i, c]] += sum(gs)
                ad = float((D.detach() - J).abs().max() / J.abs().max())
                sel = _ref_points(n)
                R = torch.zeros(len(sel), n + 2, dtype=F64)
                for r_i, i in enumerate(sel):
                    k, w = MPR.ref_ds(fam, kw, lib, n, MPR.mp.mpf(float(t[i])), d)
                    for c in range(3):
                        R[r_i, k + c] = float(w[c])
                sc = float(R.abs().max())
                f_mp = float((D.detach()[sel] - R).abs().max()) / sc
                a_mp = float((J[sel] - R).abs().max()) / sc
                rows.append({"family": fam, "param": pname, "lib_param": lib, "sign": sign, "n": n,
                             "deriv": d, "fd_rel": fd_rel, "min_fd_rel": min(fd_rel.values()),
                             "autograd_rel": ad, "formula_vs_mp": f_mp, "autograd_vs_mp": a_mp,
                             "n_ref_points": len(sel),
                             "pass": (f_mp <= TOL_MP and a_mp <= TOL_MP
                                      and min(fd_rel.values()) <= 1e-8)})
    return rows


def gate_dt():
    """d_t of the basis (deriv=1) vs autograd of the values, per family and n; edge intervals separate."""
    rows = []
    for fam in H.SPLINE_FAMILIES:
        for n in NS:
            B = MinimalSplineBasis(H.basis_config(fam, n))
            t = _points(n).clone().requires_grad_(True)
            V = B.basis(t, 0)
            dV = B.basis(t, 1).detach()
            G = torch.zeros_like(dV)
            for j in range(n + 2):
                (g,) = torch.autograd.grad(V[:, j].sum(), t, retain_graph=True)
                G[:, j] = g
            err = (dV - G).abs().max(dim=1).values
            edge = torch.zeros(t.numel(), dtype=torch.bool)
            edge[:25] = True
            edge[-25:] = True
            sc = float(dV.abs().max())
            rows.append({"family": fam, "n": n, "interior_rel": float(err[~edge].max()) / sc,
                         "boundary_rel": float(err[edge].max()) / sc,
                         "pass": float(err.max()) / sc <= 1e-10})
    return rows


# --------------------------------------------------------------------------
#  Part D
# --------------------------------------------------------------------------

T_EVAL = torch.linspace(-1.0, 1.0, 2002, dtype=F64)[1:-1]       # 2000 interior points


def edge_deriv(model, variant, t):
    """g'(t) of the single edge of an L = 1, [1, 1] network.

    Minimal splines: explicit basis derivative (deriv=1) times the coefficients;
    controls (Chebyshev, cubic B): autograd of the edge with respect to t.
    """
    lay = model.layers[0]
    if variant in H.SPLINE_FAMILIES:
        return (lay.basis.basis(t, 1) @ lay.coef[0, 0]).detach()
    tt = t.detach().clone().requires_grad_(True)
    g = H.edge_functions(model, 0, tt)[:, 0, 0]
    (d,) = torch.autograd.grad(g.sum(), tt)
    return d.detach()


def e_prime(model, variant, target):
    fp = target.grad(T_EVAL[:, None])[:, 0]
    gp = edge_deriv(model, variant, T_EVAL)
    return float(torch.sqrt(((gp - fp) ** 2).mean()) / fp.abs().max())


def worker(job):
    tgt = T.get_target(job["target"])
    data = H.make_data(tgt)
    m = H.build_model(job["variant"], [1, 1], job["n"])
    ext = EXT if job["seed"] in (1, 2) else None
    r = H.train_tol(m, data, job["seed"], cap=CAP, extend_to=ext, tols=(1e-12,), stop_tol=1e-12,
                    metric="train")  # README-p5/p6: test plays no role in stopping or report point
    r["e_prime"] = e_prime(m, job["variant"], tgt)
    r["n_coef_edge"] = H.n_coef_per_edge(job["variant"], job["n"])
    return r


def lsq_part(targets):
    out = {}
    for tg in targets:
        tgt = T.get_target(tg)
        x_tr, y_tr, x_te, y_te = H.make_data(tgt)
        for v in H.VARIANTS:
            for n in NS:
                m = H.build_model(v, [1, 1], n)
                H.lsq_one_layer(m, x_tr, y_tr)
                out[f"{tg}|{v}|{n}"] = {"rmse_test": H._rmse(m, x_te, y_te), "e_prime": e_prime(m, v, tgt)}
    own = {"f_T": "T", "f_H": "H", "f_EP": "EP", "f_ET": "ET"}
    floor = {}
    for tg, fam in own.items():
        tgt = T.get_target(tg)
        x_tr, y_tr, _, _ = H.make_data(tgt)
        vals = []
        for n in NS:
            m = H.build_model(fam, [1, 1], n)
            H.lsq_one_layer(m, x_tr, y_tr)
            vals.append(e_prime(m, fam, tgt))
        floor[tg] = max(vals)
    return {"lsq": out, "noise_floor_by_target": floor, "noise_floor": max(floor.values())}


def plan(mode):
    tgs = ["f_ET"] if mode == "pilot" else TARGETS
    seeds = (1, 2) if mode == "pilot" else (1, 2, 3, 4, 5)
    jobs = []
    for tg in tgs:
        for v in H.VARIANTS:
            for n in NS:
                for s in seeds:
                    jobs.append({"id": f"{tg}|{v}|{n}|{s}", "target": tg, "variant": v, "n": n, "seed": s})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "full", "plan"), required=True)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--force-d", action="store_true",
                    help="run part D even if part S failed (diagnostic only; flagged in meta)")
    a = ap.parse_args()
    raw = os.path.join(_HERE, "raw")
    if a.mode == "plan":
        print(len(plan("full")), "training jobs")
        return
    torch.set_num_threads(1)
    prov = H.provenance()
    S, G = part_S(), gate_dt()
    H.write_json(os.path.join(raw, f"{a.mode}-S.json"),
                 {"protocol": "T-ML-6 r3", "provenance": prov, "part_S": S, "gate_dt": G,
                  "S_pass": all(r["pass"] for r in S), "gate_pass": all(r["pass"] for r in G)})
    s_ok = all(r["pass"] for r in S) and all(r["pass"] for r in G)
    if not s_ok:
        print("[T-ML-6] part S or gate FAILED -> stop (protocol: report to roles 03/08)", flush=True)
        if not a.force_d:
            return
        print("[T-ML-6] --force-d: part D run as a diagnostic, NOT protocol evidence", flush=True)
    jobs = plan(a.mode)
    lsq = lsq_part(["f_ET"] if a.mode == "pilot" else TARGETS)
    H.write_json(os.path.join(raw, f"{a.mode}-lsq.json"), {"provenance": prov, **lsq})
    H.write_json(os.path.join(raw, f"{a.mode}-meta.json"),
                 {"protocol": "T-ML-6 r3+p5+p6", "mode": a.mode, "provenance": prov, "n_jobs": len(jobs),
                  "cap": CAP, "extend_to_seeds_1_2": EXT, "part_S_passed": s_ok,
                  "diagnostic_only": (not s_ok)})
    run_jobs(jobs, worker, os.path.join(raw, f"{a.mode}.jsonl"), a.nproc)


if __name__ == "__main__":
    main()
