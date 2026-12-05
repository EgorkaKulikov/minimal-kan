"""T-ML-6 r3 + p5 + p6 (former experiments/paper-ml/T-ML-6/run_tml6_deriv.py, run_tml6_supp.py, tml6_mpref.py):
derivatives of an edge with respect to its input t (part D, supp L = 2) and to its shape s (part S, gate d/dt).

Batches of the task ``synthetic-jobs`` (protocol ``tml6``):
  full-S    one deterministic record: part S (d omega / ds: kernel formula of the library by forward-mode AD,
            ``minimal_kan.fit.dbasis_dshape``, against central differences, autograd and an mpmath reference)
            and the gate d/dt (basis deriv = 1 against autograd); the former raw/full-S.json (+ full-meta.json);
  full-lsq  one deterministic record: least-squares ceiling and noise floor (former raw/full-lsq.json);
  full      1680 training jobs, 7 variants x 12 targets x n in {5, 10, 20, 40} x seeds 1-5 (former raw/full.jsonl);
  supp      280 training jobs, L = 2 [2, 5, 1], comp2d_harm, seeds 1-10 (former raw/supp-L2.jsonl).
Training: Adam lr 1e-2, full batch, float64; stop at TRAINING RMSE <= 1e-12 (``metric="train"``: the edit of the
published run, PROVENANCE-full.diff) or 20000 epochs, doubling to 40000 on seeds 1, 2; reported point = minimal
training RMSE.  e' = ||g' - f'||_2 / ||f'||_inf on 2000 interior points; g' of a minimal-spline edge by the
explicit basis derivative (``minimal_kan.nn.KANLayer.derivative``), of the controls by autograd.
"""
from __future__ import annotations

from ...common.formatting import binom_two_sided as _binom_core

from ...common.jsonio import jsonable

from ...common.families import SHAPE_ALIASES

from typing import Any, Dict, List

import mpmath as mp
import torch

from . import (Protocol, _node, _path, _read_jsonl, data_tuple, lsq_one_layer, model_for, n_coef_per_edge,
               protocol, rmse, target, train_tol)

F64 = torch.float64
CAP, EXT = 20000, 40000
DETUNE = (-0.35, -0.20, -0.05, 0.05, 0.20, 0.35)
TARGETS = ["f_T"] + [f"f_T{d:+.2f}" for d in DETUNE] + ["f_H", "f_EP", "f_ET", "runge", "mixed"]
NS = (5, 10, 20, 40)
VARIANTS = ("B", "T", "H", "EP", "ET", "cheb", "cubicB")
SPLINE_FAMILIES = ("B", "T", "H", "EP", "ET")
SUPP_TARGET, SUPP_WIDTHS, SUPP_SEEDS = "comp2d_harm", [2, 5, 1], tuple(range(1, 11))
TOL_MP = 1e-10
META_PROTOCOL = "T-ML-6 r3+p5+p6"

# (family, library shape {name: value}, differentiated parameter, sign, protocol name, mpmath kw)
# EP: s = (p, q) -> ExpRates(l1 = -q, l2 = -p); d/dp = -d/dl2, d/dq = -d/dl1.
S_CASES = [("T", {"gamma": 3.0}, "gamma", 1.0, "gamma", {"gamma": 3.0}),
           ("H", {"kappa": 3.0}, "kappa", 1.0, "kappa", {"p": 3.0, "q": 3.0}),
           ("EP", {"l1": -3.0, "l2": -1.0}, "l2", -1.0, "p", {"l1": -3.0, "l2": -1.0}),
           ("EP", {"l1": -3.0, "l2": -1.0}, "l1", -1.0, "q", {"l1": -3.0, "l2": -1.0}),
           ("ET", {"mu": 1.0, "gamma": 1.4}, "mu", 1.0, "mu", {"mu": 1.0, "gamma": 1.4}),
           ("ET", {"mu": 1.0, "gamma": 1.4}, "gamma", 1.0, "gamma", {"mu": 1.0, "gamma": 1.4})]


# -- mpmath reference of part S (former tml6_mpref.py, dps = 50, verbatim) ---------------------------------
def _mp_phi(fam, kw, t, der):
    if fam == "T":
        g = kw["gamma"]
        return mp.matrix([der == 0, g ** der * mp.sin(g * t + der * mp.pi / 2),
                          g ** der * mp.cos(g * t + der * mp.pi / 2)])
    if fam == "H":
        k = kw["p"]
        if der == 0:
            return mp.matrix([1, mp.sinh(k * t), mp.cosh(k * t)])
        return mp.matrix([0, k * mp.cosh(k * t), k * mp.sinh(k * t)])
    if fam == "EP":
        l1, l2 = kw["l1"], kw["l2"]
        return mp.matrix([der == 0, l1 ** der * mp.e ** (l1 * t), l2 ** der * mp.e ** (l2 * t)])
    mu, g = kw["mu"], kw["gamma"]
    e, c, s = mp.e ** (-mu * t), mp.cos(g * t), mp.sin(g * t)
    if der == 0:
        return mp.matrix([1, e * c, e * s])
    return mp.matrix([0, e * (-mu * c - g * s), e * (-mu * s + g * c)])


def _mp_cross(u, v):
    return mp.matrix([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])


def _mp_omega(fam, kw, n, tt, d):
    """(k, [omega_{k-2}, omega_{k-1}, omega_k]^{(d)}(tt)) on the interval k containing tt."""
    a, h = mp.mpf(-1), mp.mpf(2) / n
    X = [a + j * h for j in range(-2, n + 3)]
    k = min(max(int(mp.floor((tt - a) / h)), 0), n - 1)
    A = mp.matrix(3, 3)
    for c, m in enumerate((k - 2, k - 1, k)):
        P1, Q1 = _mp_phi(fam, kw, X[m + 3], 0), _mp_phi(fam, kw, X[m + 3], 1)
        D = _mp_cross(_mp_phi(fam, kw, X[m + 4], 0), _mp_phi(fam, kw, X[m + 4], 1))
        al = sum(D[i] * P1[i] for i in range(3)) / sum(D[i] * Q1[i] for i in range(3))
        for r in range(3):
            A[r, c] = P1[r] - al * Q1[r]
    return k, mp.lu_solve(A, _mp_phi(fam, kw, tt, d))


# library / config shape name -> keyword of the mpmath reference (_mp_omega): H rate kappa is 'p' there
_MP_KEY = {v: k for k, v in SHAPE_ALIASES["H"].items()}


def mp_ref_ds(fam, kw, lib, n, tt, d, eta=None):
    """Central difference in s at 50 digits (eta = 1e-20) of the mpmath basis values."""
    with mp.workdps(50):
        eta = mp.mpf("1e-20") if eta is None else eta
        up = {k: mp.mpf(v) for k, v in kw.items()}
        dn = {k: mp.mpf(v) for k, v in kw.items()}
        key = _MP_KEY.get(lib, lib)
        up[key] += eta
        dn[key] -= eta
        k, wu = _mp_omega(fam, up, n, mp.mpf(tt), d)
        _, wd = _mp_omega(fam, dn, n, mp.mpf(tt), d)
        return k, [float((wu[i] - wd[i]) / (2 * eta)) for i in range(3)]


# -- part S and the gate d/dt (former part_S, gate_dt) on minimal_kan.basis / minimal_kan.fit -------------
def _basis(fam: str, n: int, shape: Dict[str, float], trainable: bool = False):
    from minimal_kan import basis as BS
    from minimal_kan.basis.grid import uniform
    if fam == "B":
        g = BS.Poly()
    elif fam == "T":
        g = BS.LocalTrig(float(shape["gamma"]), trainable=trainable)
    elif fam == "H":
        g = BS.LocalHyp(float(shape["kappa"]), trainable=trainable)
    elif fam == "EP":
        g = BS.ExpRates(float(shape["l1"]), float(shape["l2"]), trainable=trainable)
    elif fam == "ET":
        g = BS.DampedTrig(float(shape["mu"]), float(shape["gamma"]), trainable=trainable)
    else:
        raise ValueError(fam)
    return BS.MinimalSplineBasis(uniform(int(n), -1.0, 1.0), g)


GATE_SHAPES = {"B": {}, "T": {"gamma": 3.0}, "H": {"kappa": 3.0}, "EP": {"l1": -3.0, "l2": -1.0},
               "ET": {"mu": 1.0, "gamma": 1.4}}


def _points(n: int) -> torch.Tensor:
    h = 2.0 / n
    loc = (torch.arange(25, dtype=F64) + 0.5) / 25
    return torch.cat([-1.0 + (k + loc) * h for k in range(n)])


def _ref_points(n: int) -> List[int]:
    """Indices into _points(n): 3 points per interval (first, middle, last of 25)."""
    return [k * 25 + j for k in range(n) for j in (0, 12, 24)]


def part_S() -> List[Dict[str, Any]]:
    from minimal_kan.fit import dbasis_dshape
    rows = []
    for fam, kw, lib, sign, pname, mkw in S_CASES:
        for n in (5, 20):
            t = _points(n)
            for d in (0, 1):
                Bt = _basis(fam, n, kw, trainable=True)
                D = dbasis_dshape(Bt, t, lib, d).detach()
                s0 = kw[lib]
                fd_rel = {}
                for eta_rel in (1e-3, 1e-4, 1e-5):
                    eta = eta_rel * abs(s0)
                    up, dn = dict(kw), dict(kw)
                    up[lib], dn[lib] = s0 + eta, s0 - eta
                    fd = (_basis(fam, n, up).eval(t, d) - _basis(fam, n, dn).eval(t, d)) / (2 * eta)
                    fd_rel[f"{eta_rel:g}"] = float((D - fd).abs().max() / fd.abs().max())
                prm = [p for nm, p in Bt.named_parameters() if nm.split(".")[-1] == lib]
                k, vals = Bt.eval_sparse(t, d)
                J = torch.zeros(t.numel(), n + 2, dtype=F64)
                for c in range(3):
                    for i in range(t.numel()):
                        gs = torch.autograd.grad(vals[i, c], prm, retain_graph=True)
                        J[i, int(k[i]) + c] += sum(gs)
                ad = float((D - J).abs().max() / J.abs().max())
                sel = _ref_points(n)
                R = torch.zeros(len(sel), n + 2, dtype=F64)
                for r_i, i in enumerate(sel):
                    kk, w = mp_ref_ds(fam, mkw, lib, n, float(t[i]), d)
                    for c in range(3):
                        R[r_i, kk + c] = w[c]
                sc = float(R.abs().max())
                f_mp = float((D[sel] - R).abs().max()) / sc
                a_mp = float((J[sel] - R).abs().max()) / sc
                rows.append({"family": fam, "param": pname, "lib_param": lib, "sign": sign, "n": n,
                             "deriv": d, "fd_rel": fd_rel, "min_fd_rel": min(fd_rel.values()),
                             "autograd_rel": ad, "formula_vs_mp": f_mp, "autograd_vs_mp": a_mp,
                             "n_ref_points": len(sel),
                             "pass": (f_mp <= TOL_MP and a_mp <= TOL_MP and min(fd_rel.values()) <= 1e-8)})
    return rows


def gate_dt() -> List[Dict[str, Any]]:
    """d/dt of the basis (deriv = 1) vs autograd of the values, per family and n; edge intervals separate."""
    rows = []
    for fam in SPLINE_FAMILIES:
        for n in NS:
            B = _basis(fam, n, GATE_SHAPES[fam])
            t = _points(n).clone().requires_grad_(True)
            V = B.eval(t, 0)
            dV = B.eval(t, 1).detach()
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


def run_S() -> Dict[str, Any]:
    S, G = part_S(), gate_dt()
    s_ok = all(r["pass"] for r in S) and all(r["pass"] for r in G)
    return {"protocol": "T-ML-6 r3", "part_S": S, "gate_dt": G, "S_pass": all(r["pass"] for r in S),
            "gate_pass": all(r["pass"] for r in G),
            "meta": {"protocol": META_PROTOCOL, "mode": "full", "n_jobs": len(plan_full()), "cap": CAP,
                     "extend_to_seeds_1_2": EXT, "part_S_passed": s_ok, "diagnostic_only": not s_ok}}


# -- part D (former worker, e_prime, lsq_part, plan) ------------------------------------------------------
T_EVAL = torch.linspace(-1.0, 1.0, 2002, dtype=F64)[1:-1]       # 2000 interior points


def edge_deriv(model, variant: str, t: torch.Tensor) -> torch.Tensor:
    """g'(t) of the single edge of an L = 1, [1, 1] network: minimal splines -- explicit basis derivative
    (``KANLayer.derivative``); controls (Chebyshev, cubic B) -- autograd of the edge with respect to t."""
    lay = model.layers[0]
    if variant in SPLINE_FAMILIES:
        with torch.no_grad():
            return lay.derivative(t[:, None], 1)[:, 0].detach()
    tt = t.detach().clone().requires_grad_(True)
    g = lay.edge_functions(tt)[:, 0, 0]
    (d,) = torch.autograd.grad(g.sum(), tt)
    return d.detach()


def e_prime(model, variant: str, tgt) -> float:
    fp = tgt.grad(T_EVAL[:, None])[:, 0]
    gp = edge_deriv(model, variant, T_EVAL)
    return float(torch.sqrt(((gp - fp) ** 2).mean()) / fp.abs().max())


def worker_full(job: Dict[str, Any]) -> Dict[str, Any]:
    tgt = target(job["target"])
    data = data_tuple(tgt)
    m = model_for(job["variant"], [1, 1], job["n"])
    ext = EXT if job["seed"] in (1, 2) else None
    # stop and report point on TRAINING RMSE (metric="train"): the code of the published run (06732b3)
    r = train_tol(m, data, job["seed"], cap=CAP, extend_to=ext, tols=(1e-12,), stop_tol=1e-12, metric="train")
    r["e_prime"] = e_prime(m, job["variant"], tgt)
    r["n_coef_edge"] = n_coef_per_edge(job["variant"], job["n"])
    return r


def lsq_part(targets=TARGETS) -> Dict[str, Any]:
    out = {}
    for tg in targets:
        tgt = target(tg)
        x_tr, y_tr, x_te, y_te = data_tuple(tgt)
        for v in VARIANTS:
            for n in NS:
                m = model_for(v, [1, 1], n)
                lsq_one_layer(m, x_tr, y_tr)
                out[f"{tg}|{v}|{n}"] = {"rmse_test": rmse(m, x_te, y_te), "e_prime": e_prime(m, v, tgt)}
    own = {"f_T": "T", "f_H": "H", "f_EP": "EP", "f_ET": "ET"}
    floor = {}
    for tg, fam in own.items():
        tgt = target(tg)
        x_tr, y_tr, _, _ = data_tuple(tgt)
        vals = []
        for n in NS:
            m = model_for(fam, [1, 1], n)
            lsq_one_layer(m, x_tr, y_tr)
            vals.append(e_prime(m, fam, tgt))
        floor[tg] = max(vals)
    return {"lsq": out, "noise_floor_by_target": floor, "noise_floor": max(floor.values())}


def plan_full() -> List[Dict[str, Any]]:
    return [{"id": f"{tg}|{v}|{n}|{s}", "target": tg, "variant": v, "n": n, "seed": s}
            for tg in TARGETS for v in VARIANTS for n in NS for s in (1, 2, 3, 4, 5)]


# -- supp L = 2 (former run_tml6_supp.py) -------------------------------------------------------------------
def e_prime_net(model, tgt, x) -> Dict[str, float]:
    xx = x.detach().clone().requires_grad_(True)
    (g,) = torch.autograd.grad(model(xx).squeeze(-1).sum(), xx)
    f = tgt.grad(x)
    out = {}
    for i in range(2):
        out[f"e_prime_{i + 1}"] = float(torch.sqrt(((g[:, i] - f[:, i]) ** 2).mean()) / f[:, i].abs().max())
    out["e_prime"] = max(out["e_prime_1"], out["e_prime_2"])
    return out


def worker_supp(job: Dict[str, Any]) -> Dict[str, Any]:
    tgt = target(SUPP_TARGET)
    data = data_tuple(tgt)
    m = model_for(job["variant"], SUPP_WIDTHS, job["n"])
    ext = EXT if job["seed"] in (1, 2) else None
    r = train_tol(m, data, job["seed"], cap=CAP, extend_to=ext, tols=(1e-12,), stop_tol=1e-12, metric="train")
    r.update(e_prime_net(m, tgt, data[2]))
    r["widths"] = list(SUPP_WIDTHS)
    return r


def plan_supp() -> List[Dict[str, Any]]:
    return [{"id": f"{SUPP_TARGET}|{v}|{n}|{s}", "variant": v, "n": n, "seed": s}
            for v in VARIANTS for n in NS for s in SUPP_SEEDS]


# -- protocol of the task synthetic-jobs --------------------------------------------------------------------
@protocol
class TML6(Protocol):
    """T-ML-6 r3 + p5 + p6: part S + gate (1 record), LSQ part (1), part D (1680 jobs), supp L = 2 (280)."""
    name = "tml6"

    def nodes(self, tp):
        out = [_node("full-S", {"part": "S"}, "lsq", "-", 0, "S"),
               _node("full-lsq", {"part": "lsq"}, "lsq", "-", 0, "lsq")]
        out += [_node("full", j) for j in plan_full()]
        out += [_node("supp", j, target_=SUPP_TARGET) for j in plan_supp()]
        return out

    def run(self, node, tp):
        part = node["job"].get("part")
        if part == "S":
            return run_S()
        if part == "lsq":
            return lsq_part()
        if node["batch"] == "supp":
            return worker_supp(node["job"])
        return worker_full(node["job"])

    def legacy(self, tp, root):
        import json
        raw = tp.get("legacy_raw") or {}
        out = []

        def load(key):
            with open(_path(root, raw[key]), encoding="utf-8") as fh:
                return json.load(fh)
        if "full-S" in raw:
            S = load("full-S")
            if "full-meta" in raw:
                S["meta"] = load("full-meta")
            out.append((_node("full-S", {"part": "S"}, "lsq", "-", 0, "S"), S))
        if "full-lsq" in raw:
            out.append((_node("full-lsq", {"part": "lsq"}, "lsq", "-", 0, "lsq"), load("full-lsq")))
        if "full" in raw:
            for row in _read_jsonl(_path(root, raw["full"])):
                out.append((_node("full", row["job"]), row.get("result") or {}))
        if "supp" in raw:
            for row in _read_jsonl(_path(root, raw["supp"])):
                out.append((_node("supp", row["job"], target_=SUPP_TARGET), row.get("result") or {}))
        return out


# =================================================================================================
#  Analysis kind ``tml6`` (former analyse_tml6.py, verbatim; supp summary of T-ML-6-supp-summarise.py)
# =================================================================================================
DETUNED = ["f_T-0.35", "f_T-0.20", "f_T-0.05", "f_T+0.05", "f_T+0.20", "f_T+0.35"]
INSPACE = {"f_T": "T", "f_H": "H", "f_EP": "EP", "f_ET": "ET"}
EQUIV = ["runge", "mixed"]
BAND = (0.8, 1.25)
TAB_HEADER = "% GENERATED by minimal_kan_bench (suite synthetic_tml, protocol tml6, mkbench analyse)"


def binom_two_sided(k, n):
    """Exact two-sided sign test p-value for k successes of n (p = 1/2) -- common.formatting / core stats."""
    return _binom_core(k, n)


def sign_ci_median(xs, level=0.95):
    """Distribution-free CI for the median by order statistics (sign method); coverage >= level."""
    import math
    xs = sorted(xs)
    n = len(xs)
    for k in range(n // 2, -1, -1):
        cov = 1 - 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        if cov >= level:
            return (xs[k], xs[n - 1 - k], cov)
    return (xs[0], xs[-1], 1 - 2 / 2 ** n)


def _cells(rows):
    from collections import defaultdict
    cells = defaultdict(list)
    bad = 0
    for r in rows:
        if r.get("error") or not r.get("result") or r["result"].get("diverged"):
            bad += 1
            continue
        j = r["job"]
        cells[(j["target"], j["variant"], j["n"])].append(r["result"]["e_prime"])
    return cells, bad


def _med(cells, tg, v, n):
    import statistics
    vals = cells.get((tg, v, n), [])
    return statistics.median(vals) if vals else None


def outcome_tml6(rs):
    """Common outcome rule on per-cell ratios r (> 1 favours ours)."""
    import statistics
    k_win = sum(1 for r in rs if r > 1)
    k_loss = sum(1 for r in rs if r < 1)
    n = k_win + k_loss
    p = binom_two_sided(k_win, n)
    lo, hi, cov = sign_ci_median(rs)
    m = statistics.median(rs)
    if p < 0.05 and k_win > k_loss:
        res = "win"
    elif p < 0.05 and k_loss > k_win:
        res = "loss"
    elif BAND[0] <= lo and hi <= BAND[1]:
        res = "equivalence"
    else:
        res = "difference not established"
    return {"n_cells": len(rs), "k_win": k_win, "k_loss": k_loss, "ties": len(rs) - n, "p_sign": p,
            "median_r": m, "ci": [lo, hi], "ci_coverage": cov, "outcome": res}


def analyse_tml6_rows(rows, lsq, S, meta) -> Dict[str, Any]:
    """T-ML-6 analysis on the rows of part D, the LSQ part, part S and the run meta."""
    cells, bad = _cells(rows)
    med = _med
    hb_cells = []
    for tg in DETUNED:
        for n in NS:
            eb, et = med(cells, tg, "B", n), med(cells, tg, "T", n)
            hb_cells.append({"target": tg, "n": n, "eB": eb, "eT": et, "r": eb / et,
                             "lsq_eB": lsq["lsq"][f"{tg}|B|{n}"]["e_prime"],
                             "lsq_eT": lsq["lsq"][f"{tg}|T|{n}"]["e_prime"],
                             "cheb": med(cells, tg, "cheb", n), "cubicB": med(cells, tg, "cubicB", n)})
    hb = outcome_tml6([c["r"] for c in hb_cells])
    hc_cells = []
    for tg in EQUIV:
        for n in NS:
            eb, et = med(cells, tg, "B", n), med(cells, tg, "T", n)
            hc_cells.append({"target": tg, "n": n, "eB": eb, "eT": et, "r": eb / et,
                             "cheb": med(cells, tg, "cheb", n), "cubicB": med(cells, tg, "cubicB", n)})
    hc = outcome_tml6([c["r"] for c in hc_cells])
    ha = []
    for tg, fam in INSPACE.items():
        for n in NS:
            ha.append({"target": tg, "family": fam, "n": n, "e_own_trained": med(cells, tg, fam, n),
                       "e_own_lsq": lsq["lsq"][f"{tg}|{fam}|{n}"]["e_prime"],
                       "e_B_trained": med(cells, tg, "B", n)})
    table_all = {f"{tg}|{v}|{n}": med(cells, tg, v, n)
                 for tg in DETUNED + list(INSPACE) + EQUIV for v in VARIANTS for n in NS}
    gap = [{"target": c["target"], "n": c["n"], "B": c["eB"] / c["lsq_eB"], "T": c["eT"] / c["lsq_eT"]}
           for c in hb_cells]
    return {"protocol": meta.get("protocol"), "provenance": meta.get("provenance"),
            "n_rows": len(rows), "n_bad": bad, "part_S_pass": S["S_pass"], "gate_dt_pass": S["gate_pass"],
            "max_formula_vs_mpmath": max(r["formula_vs_mp"] for r in S["part_S"]),
            "noise_floor": lsq["noise_floor"], "noise_floor_by_target": lsq["noise_floor_by_target"],
            "H6b": hb, "H6b_cells": hb_cells, "H6c": hc, "H6c_cells": hc_cells, "H6a": ha,
            "train_over_lsq_H6b": gap, "medians_all": table_all}


def _fmt(x):
    import math
    if x is None:
        return "--"
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    return f"${x / 10 ** e:.1f}\\cdot10^{{{e}}}$"


def _lab(tg):
    if tg.startswith("f_T") and len(tg) > 3:
        d = float(tg[3:])
        return f"$\\delta={'+' if d > 0 else '-'}{abs(d) * 100:.0f}\\,\\%$"
    return tg


def tml6_tables(out) -> Dict[str, str]:
    """tab_tml6_H6b.tex, tab_tml6_H6c.tex (former write_tex; first line = generator header)."""
    res = {}
    for name, key, rcol, lab in (("tab_tml6_H6b.tex", "H6b_cells", "$r=e'_B/e'_T$", _lab),
                                 ("tab_tml6_H6c.tex", "H6c_cells", "$r$", str)):
        lines = [TAB_HEADER, "\\begin{tabular}{lrrrrrr}", "\\hline",
                 f"Target & $n$ & $e'_{{B}}$ & $e'_{{T}}$ & {rcol} & Cheb. & cubic B \\\\", "\\hline"]
        for c in out[key]:
            lines.append(f"{lab(c['target'])} & {c['n']} & {_fmt(c['eB'])} & {_fmt(c['eT'])} & {c['r']:.2f} & "
                         f"{_fmt(c['cheb'])} & {_fmt(c['cubicB'])} \\\\")
        lines += ["\\hline", "\\end{tabular}"]
        res[name] = "\n".join(lines) + "\n"
    return res


def _sfmt(x):
    import math
    return "nan" if x is None or not math.isfinite(x) else f"{x:.2e}"


def _med_rng(v):
    import math
    import statistics as st
    v = [x for x in v if x is not None and math.isfinite(x)]
    if not v:
        return "—"
    return f"{_sfmt(st.median(v))} [{_sfmt(min(v))}; {_sfmt(max(v))}]"


def supp_summary(rows) -> Dict[str, Any]:
    """Descriptive summary of the supp run (former T-ML-6-supp-summarise.py, no test, no thresholds):
    per (variant, n) medians [min; max] over seeds; ratio e'_B / e'_phi of seed medians and seed-paired."""
    import statistics as st
    from collections import defaultdict
    errs = [r["id"] for r in rows if r.get("error") or r.get("result") is None]
    ok = [r for r in rows if not (r.get("error") or r.get("result") is None)]
    cell = defaultdict(dict)
    for r in ok:
        j, res = r["job"], r["result"]
        cell[(j["variant"], j["n"])][j["seed"]] = res
    div = sum(1 for r in ok if r["result"].get("diverged"))
    keys = ("e_prime", "e_prime_1", "e_prime_2", "rmse_test", "rmse_train")
    cells, ratios = [], []
    for v in VARIANTS:
        for n in NS:
            c = cell.get((v, n), {})
            if c:
                rs = list(c.values())
                cells.append({"variant": v, "n": n, "seeds": len(rs),
                              **{k: _med_rng([x[k] for x in rs]) for k in keys}})
    for v in VARIANTS[1:]:
        for n in NS:
            b, c = cell.get(("B", n), {}), cell.get((v, n), {})
            if not b or not c:
                continue
            mb = st.median(x["e_prime"] for x in b.values())
            mv = st.median(x["e_prime"] for x in c.values())
            pr = [b[s]["e_prime"] / c[s]["e_prime"] for s in sorted(set(b) & set(c)) if c[s]["e_prime"] > 0]
            ratios.append({"variant": v, "n": n, "ratio_of_medians": mb / mv, "paired": _med_rng(pr),
                           "pairs": len(pr), "pairs_gt_1": sum(p > 1 for p in pr)})
    return {"n_rows": len(rows), "errors": errs, "diverged": div, "cells": cells, "ratios": ratios}


def supp_table(s) -> str:
    L = [f"<!-- {TAB_HEADER[2:]} -->",
         "# T-ML-6 supp (L = 2) — descriptive summary (no hypotheses)", "",
         f"Target {SUPP_TARGET}, network {SUPP_WIDTHS}, budget {CAP} epochs (seeds 1–2 up to {EXT}). "
         f"Records {s['n_rows']}, errors {len(s['errors'])}, divergences {s['diverged']}.",
         "Cell format: median over seeds [min; max]. e′ = max(e′₁, e′₂), "
         "e′ᵢ = ‖∂N/∂tᵢ − ∂f/∂tᵢ‖₂/‖∂f/∂tᵢ‖∞ on 2000 test points. Report point: minimum training RMSE.",
         "", "## e′ and RMSE by (variant, n)", "",
         "| variant | n | seeds | e′ | e′₁ | e′₂ | RMSE_test | RMSE_train |", "|---|---|---|---|---|---|---|---|"]
    for c in s["cells"]:
        L.append(f"| {c['variant']} | {c['n']} | {c['seeds']} | {c['e_prime']} | {c['e_prime_1']} | "
                 f"{c['e_prime_2']} | {c['rmse_test']} | {c['rmse_train']} |")
    L += ["", "## Ratio e′_B / e′_φ (prespecified report; > 1 means smaller error for φ)", "",
          "| variant | n | ratio of medians | paired by seed: median [min; max] | pairs | pairs > 1 |",
          "|---|---|---|---|---|---|"]
    for r in s["ratios"]:
        L.append(f"| {r['variant']} | {r['n']} | {r['ratio_of_medians']:.3g} | {r['paired']} | {r['pairs']} | "
                 f"{r['pairs_gt_1']} |")
    L.append("")
    if s["errors"]:
        L.append("Records with errors: " + ", ".join(s["errors"]))
    return "\n".join(L) + "\n"


def analyse_tml6(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    """analysis.yaml kind ``tml6``: records of task synthetic-jobs (protocol tml6) -> former raw/analysis.json
    (key ``analysis``) and the descriptive supp summary (key ``supp``, absent without supp records)."""
    from . import records_by_batch
    b = records_by_batch(records)
    S = b["full-S"][0]["result"]
    a = analyse_tml6_rows(b["full"], b["full-lsq"][0]["result"], S, S.get("meta") or {})
    a = jsonable(a)
    out = {"kind": "tml6", "n_records": len(records), "analysis": a,
           "summary": [f"H6b: {a['H6b']['outcome']} ({a['H6b']['k_win']}/{a['H6b']['n_cells']}, "
                       f"p {a['H6b']['p_sign']:.3g}); H6c: {a['H6c']['outcome']}; part S {a['part_S_pass']}, "
                       f"gate {a['gate_dt_pass']}"]}
    if "supp" in b:
        out["supp"] = jsonable(supp_summary(b["supp"]))
    return out


def tables_tml6(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    t = tml6_tables(res["analysis"])
    if "supp" in res:
        t["supp-summary.md"] = supp_table(res["supp"])
    return t


def _register() -> None:
    from ...analysis import register_analysis
    register_analysis("tml6", analyse_tml6, tables_tml6)


_register()
