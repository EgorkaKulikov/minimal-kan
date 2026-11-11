"""One ES1 / ES3 collocation cell (former run_es1.cell, run_es3.cell, es_common.run_cell)."""
from __future__ import annotations

import math



from ...common import ode as C
from ...common.ode import solve
from ...common.ode_exact import WD, es1_exact, problem


def es1_cell(fid, eps, N, gname, scheme, gen):
    u, du, f = es1_exact(fid, eps)
    tl = max(0.0, 1 - 3 * eps * math.log(1 / eps))
    T = C.test_grid(0.0, 1.0, [(tl, 1.0)])
    masks = {"E_layer": T >= tl, "E_out": T < tl}
    rec = dict(eN=eps * N, t_layer=tl)
    x = C.grid(gname, N, eps)
    bas = C.basis(gen, x, {"lam": 1 / eps})
    rec.update(solve(bas, lambda t: (0.0, 1.0, -eps), lambda t: f(C.np_(t)),
                     [(0.0, 0, 0.0), (1.0, 0, 0.0)], C.colloc(x, scheme), u, du, None, T, masks))
    return rec


def es3_cell(pid, eps, N, gname, scheme, gen):
    P = problem(pid, eps)
    T = C.test_grid(P["a"], P["b"], P["layers"])
    x = C.grid(gname, N, eps, P["a"], P["b"])
    hmax = float((x[1:] - x[:-1]).max())
    om = {"ET": WD, "T3": 3.0, "T1": 1.0}.get(gen)
    rec = dict(max_h=hmax, omega_h=None if om is None else om * hmax,
               exist_ok=None if om is None else bool(om * hmax < math.pi))
    bas = C.basis(gen, x, P["prm"])
    rec.update(solve(bas, P["co"], lambda t: P["f"](C.np_(t)), P["bc"], C.colloc(x, scheme),
                     P["u"], P["du"], P["d2u"], T, {}))
    return rec


ES1 = dict(gens=["B", "TE", "EP", "CB3", "CHEB"], grids=["uniform", "shishkin_right", "geometric"],
           eps=[1e-1, 1e-2, 1e-3, 1e-4], ns=[8, 16, 32, 64], fs=["f1", "f2"],
           schemes=["quarter", "mid", "node04"])
ES3 = dict(ns=[8, 16, 32, 64], eps=[1e-1, 1e-2, 1e-3, 1e-4], scheme="quarter")


def es1_combos():
    for fid in ES1["fs"]:
        for eps in ES1["eps"]:
            for N in ES1["ns"]:
                for g in ES1["grids"]:
                    for s in ES1["schemes"]:
                        for gen in ES1["gens"]:
                            adm = C.ADMISSIBLE[s]
                            if adm is None or gen in adm:
                                yield fid, eps, N, g, s, gen


def es3_combos():
    for pid in "abcd":
        P = problem(pid, 0.1)
        for eps in (ES3["eps"] if pid == "a" else [None]):
            for N in ES3["ns"]:
                for g in P["grids"]:
                    for gen in P["gens"]:
                        yield pid, eps, N, g, ES3["scheme"], gen
