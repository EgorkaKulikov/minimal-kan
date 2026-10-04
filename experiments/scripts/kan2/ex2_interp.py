# -*- coding: utf-8 -*-
"""EX2 interpretability, relaxed class check (plan -EX-p9, fixed before freeze): cls_ok_rel = es2_stlsq.cls_ok after
dropping terms with relative contribution ||c_j phi_j||/||f|| < RT on the test grid; defined only if the refined
support has <= 8 terms (es2_stlsq stores the top 8), otherwise False."""
import numpy as np
import es2_stlsq as ST
RT = 1e-3


def relax(S, it, rt=RT):
    if it["n_terms"] > 8:
        return False
    T, t = S["T"], S["tt"]
    nf = np.linalg.norm(T["f"](t))
    keep = [(q[0], q[1], q[2]) for q in it["terms"]
            if np.linalg.norm(ST.dic([(q[0], q[1], q[2])], t)[:, 0] * q[3]) / nf >= rt]
    return bool(ST.cls_ok(keep, T["fam"], T["th"]))


def formula(S, y, ref=((0.25, 11),)):
    """Formula recovery (A-44 (a), A-45 M2): theta~ = argmin_(k,m) LSQ residual of the model values y on the fit grid in
    the ET class span{1, e^{-kt}cos mt, e^{-kt}sin mt}: grid es24_common.GRID['ET'] + one refinement (basin), then
    continuous Nelder-Mead (xatol 1e-12, fatol 1e-16), no grid quantisation. e_theta_fit = |theta~-theta*|/|theta*|."""
    from es24_common import GRID
    from scipy.optimize import minimize
    t, y = S["tf"], np.asarray(y, float)

    def r(k, m):
        A = ST.dic([("p", 0., 0.), ("c", k, m), ("s", k, m)], t)
        return float(np.linalg.norm(A @ np.linalg.lstsq(A, y, rcond=None)[0] - y) / np.linalg.norm(y))
    b = min((r(k, m), k, m) for k in GRID["ET"][0] for m in GRID["ET"][1])
    for w, n in ref:
        g = 1 + w * np.linspace(-1, 1, n)
        b = min([b] + [(r(b[1] * u, b[2] * v), b[1] * u, b[2] * v) for u in g for v in g])
    o = minimize(lambda z: r(*z), [b[1], b[2]], method="Nelder-Mead",
                 options=dict(xatol=1e-12, fatol=1e-16, maxiter=4000))
    rf, k, m = (o.fun, *o.x) if o.fun <= b[0] else b
    th = np.asarray(S["T"]["th"], float)
    return dict(e_theta_fit=float(np.hypot(k - th[0], m - th[1]) / np.linalg.norm(th)), r_fit=float(rf),
                theta_fit=[float(k), float(m)])


SPECV = ("spec", "spec+0.05", "spec-0.05", "spec_hat_n")
NA = "not applicable: basis without a shape parameter, formula not readable from coefficients (no K1 / chain columns)"


def direct(S, v, y, seed=1):
    """Secondary (A-45 M2): direct reading of the formula from coefficients, no fit of theta (ES2 s2b on chain columns):
    spec variants only; theta = generator parameter (delta preset, theta-hat_n searched); alpha vs alpha* at theta*."""
    if v not in SPECV:
        return dict(dir_note=NA)
    import ex2_common as X2
    import es24_common as E
    T = S["T"]
    th = np.asarray(X2.th(S, v, seed), float)
    B = X2.G.make("spec", X2.NB, T, th)[0]
    c, res = X2.lsq.fit_edge(B, S["tf"], np.asarray(y, float))
    al, smin = E.s2b(B, c, "ET", th)
    al0 = np.asarray(E.target("ET", T["th"], T["a"], T["b"])["al"], float)
    return dict(e_theta_dir=float(np.linalg.norm(th - T["th"]) / np.linalg.norm(T["th"])),
                e_al_dir=float(np.linalg.norm(al - al0) / np.linalg.norm(al0)), r_dir=float(res / np.linalg.norm(y)))
