"""EX2 interpretability (former ex2_common.interp, ex2_interp.relax / formula / direct, es24_common.s2b).
Numerics verbatim."""
from __future__ import annotations

import numpy as np

from minimal_kan.fit import lsq

from ..ec1 import _base as E
from ..ec1 import _cell as G
from ....common import stlsq as ST

RT = 1e-3
GRID_ET = E.GRID["ET"]
SPECV = ("spec", "spec+0.05", "spec-0.05", "spec_hat_n")
NA = "not applicable: basis without a shape parameter, formula not readable from coefficients (no K1 / chain columns)"


def stlsq(S, yf, yv):
    T = S["T"]
    o = ST.stlsq_variant(dict(T, df=T["d1"]), ((S["tf"], yf), (S["tv"], yv), (S["tt"], None)), True)["refined"]
    cs = [q for q in o["terms"] if q[0] in "cs"]
    k, m = max(cs, key=lambda q: abs(q[3]))[1:3] if cs else (None, None)
    e = None if k is None else float(np.hypot(k - T["th"][0], m - T["th"][1]) / np.linalg.norm(T["th"]))
    return dict(cls_ok=bool(o["cls_ok"]), e_theta=e, n_terms=o["n_terms"], val_err=o["val_err"], terms=o["terms"])


def relax(S, it, rt=RT):
    if it["n_terms"] > 8:
        return False
    T, t = S["T"], S["tt"]
    nf = np.linalg.norm(T["f"](t))
    keep = [(q[0], q[1], q[2]) for q in it["terms"]
            if np.linalg.norm(ST.dic([(q[0], q[1], q[2])], t)[:, 0] * q[3]) / nf >= rt]
    return bool(ST.cls_ok(keep, T["fam"], T["th"]))


def formula(S, y, ref=((0.25, 11),)):
    """theta~ = argmin_(k,m) LSQ residual of y in span{1, e^{-kt}cos mt, e^{-kt}sin mt}: grid + one refinement, then
    Nelder-Mead (xatol 1e-12, fatol 1e-16). e_theta_fit = |theta~-theta*|/|theta*|."""
    from scipy.optimize import minimize
    t, y = S["tf"], np.asarray(y, float)

    def r(k, m):
        A = ST.dic([("p", 0., 0.), ("c", k, m), ("s", k, m)], t)
        return float(np.linalg.norm(A @ np.linalg.lstsq(A, y, rcond=None)[0] - y) / np.linalg.norm(y))
    b = min((r(k, m), k, m) for k in GRID_ET[0] for m in GRID_ET[1])
    for w, n in ref:
        g = 1 + w * np.linspace(-1, 1, n)
        b = min([b] + [(r(b[1] * u, b[2] * v), b[1] * u, b[2] * v) for u in g for v in g])
    o = minimize(lambda z: r(*z), [b[1], b[2]], method="Nelder-Mead",
                 options=dict(xatol=1e-12, fatol=1e-16, maxiter=4000))
    rf, k, m = (o.fun, *o.x) if o.fun <= b[0] else b
    th = np.asarray(S["T"]["th"], float)
    return dict(e_theta_fit=float(np.hypot(k - th[0], m - th[1]) / np.linalg.norm(th)), r_fit=float(rf),
                theta_fit=[float(k), float(m)])


def s2b(B, c, fam, th):
    """S2-b (former es24_common.s2b, ET/EP branch): alpha_k = M_k beta_k on every cell, median over k."""
    A, o = (E.np_(v) for v in B.chain_columns())
    c, T = E.np_(c), np.linspace(B.a, B.b, 7)
    P = E.phimat(fam, th, T)
    al, sm = [], []
    for k in range(A.shape[0]):
        Mk = np.linalg.lstsq(P, E.phimat(fam, th, T - o[k]), rcond=None)[0]
        al.append(Mk @ np.linalg.solve(A[k], c[k:k + 3]))
        sm.append(np.linalg.svd(A[k], compute_uv=False)[-1])
    return np.median(np.array(al), 0), float(min(sm))


def direct(S, v, y, th_v):
    """Direct reading of the formula from coefficients (spec variants only); th_v = generator parameter."""
    if v not in SPECV:
        return dict(dir_note=NA)
    T = S["T"]
    th = np.asarray(th_v, float)
    B = G.make("spec", 12, T, th)[0]
    c, res = lsq.fit_edge(B, S["tf"], np.asarray(y, float))
    al, smin = s2b(B, c, "ET", th)
    al0 = np.asarray(E.target("ET", T["th"], T["a"], T["b"])["al"], float)
    return dict(e_theta_dir=float(np.linalg.norm(th - T["th"]) / np.linalg.norm(T["th"])),
                e_al_dir=float(np.linalg.norm(al - al0) / np.linalg.norm(al0)), r_dir=float(res / np.linalg.norm(y)))


def interp(S, yf, yv, v, th_v):
    it = stlsq(S, yf, yv)
    return dict(formula(S, yf), **direct(S, v, yf, th_v), stlsq=dict(cls_ok=it["cls_ok"], cls_ok_rel=relax(S, it),
                                                                    e_theta=it["e_theta"], n_terms=it["n_terms"]))

