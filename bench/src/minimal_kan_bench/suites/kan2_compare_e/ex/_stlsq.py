"""Copy of suite shape_e/_stlsq.py (a suite imports no other suite), used by EX2 interpretability
(former run_ex2 -> ex2_common.interp -> es2_stlsq).
ES2 baseline: own numpy STLSQ (sequential thresholded ridge LSQ, as in SINDy; not pysindy).

Former experiments/kan2/scripts/es2_stlsq.py + stlsq_dict.py (A-23) + stlsq_select.py (A-22), same
numerics. Experiment-side baseline (not a KAN edge basis, hence not in minimal_kan.baselines).
Dictionary grid: {1,t,t^2,t^3, e^{-kt}, e^{-kt}cos mt, e^{-kt}sin mt}, k = decay axis of GRID[fam],
m = beta axis of GRID["ET"]; oracle = grid + true non-polynomial terms of the target. Columns at unit
l2 norm on the fit points; threshold tau = logspace(-4,0,13)*max|c_ridge|, sparsest with
val <= 1.05*min + 1e-10; at most K_fit-1 active terms; final unregularized refit on the support.
"""
from __future__ import annotations

import numpy as np

from minimal_kan.fit import lsq

from ..ec1 import _base as E

ALPHA, LMAX = 0.05, 6
NTAU, TLO, TOL, ITER = 13, 1e-4, 1.05, 20
FLOOR = 1e-10   # A-23: absolute floor on the validation error (round-off level)
VARIANTS = ("grid", "oracle")
THRS = "A-22: logspace(-4,0,13)*max|c_lsq|, sparsest with val<=1.05*min"
POLY = [("p", float(d), 0.) for d in range(4)]
TRUE = {"ET": lambda t: [("p", 0, 0), ("c", t[0], t[1]), ("s", t[0], t[1])],
        "EP": lambda t: [("p", 0, 0), ("e", t[0], 0), ("e", t[1], 0)],
        "TE": lambda t: [("p", 0, 0), ("p", 1, 0), ("e", t[0], 0)]}
RT = 1e-9
REF = ((0.25, 11), (0.05, 11))   # former es24_common.REF: theta_i*(1+w*linspace(-1,1,m))


# ------------------------------------------------------------------ dictionaries (A-23)
def true_terms(fam, th):
    return [(ty, float(k), float(m)) for ty, k, m in TRUE[fam](th) if ty != "p"]


def _has(spec, q):
    return any(s[0] == q[0] and abs(s[1] - q[1]) <= RT * abs(q[1])
               and abs(s[2] - q[2]) <= RT * max(abs(q[2]), 1.) for s in spec)


def add_true(spec, fam, th):
    out = list(spec)
    for q in true_terms(fam, th):
        if not _has(out, q):
            out.append(q)
    return out


def spec0(fam, th=None, oracle=False):
    ks, ms = E.GRID[fam][0], E.GRID["ET"][1]
    sp = POLY + [("e", float(k), 0.) for k in ks] + [
        (s, float(k), float(m)) for s in "cs" for k in ks for m in ms]
    return add_true(sp, fam, th) if oracle else sp


# ------------------------------------------------------------------ threshold selection (A-22)
def ridge(D, y, alpha):
    k = D.shape[1]
    A = np.vstack([D, np.sqrt(alpha) * np.eye(k)])
    return np.linalg.lstsq(A, np.concatenate([y, np.zeros(k)]), rcond=None)[0]


def sweep(D, y, tau, cap, c0, alpha):
    n, xi, und, prev, it = D.shape[1], c0.copy(), False, None, 0
    for it in range(1, ITER + 1):
        big = np.abs(xi) >= tau
        if big.sum() > cap:
            und, big = True, np.isin(np.arange(n), np.argsort(-np.abs(xi))[:cap])
        if prev is not None and np.array_equal(big, prev):
            break
        prev, xi = big, np.zeros(n)
        if not big.any():
            break
        xi[big] = ridge(D[:, big], y, alpha)
    big = xi != 0
    if big.any():
        xi[big] = np.linalg.lstsq(D[:, big], y, rcond=None)[0]
    return xi, und, it


def select(D, y, Dv, yv, cap, err, alpha):
    c0 = ridge(D, y, alpha)
    cmax = max(float(np.abs(c0).max()), 1e-300)
    res = []
    for r in np.logspace(np.log10(TLO), 0, NTAU):
        xi, und, it = sweep(D, y, r * cmax, cap, c0, alpha)
        res.append((float(err(Dv @ xi, yv)), int(np.count_nonzero(xi)), float(r), xi, und, it))
    emin = np.nanmin([q[0] for q in res])
    ok = [q for q in res if q[0] <= TOL * emin + FLOOR] or res
    e, nt, r, xi, und, it = min(ok, key=lambda q: (q[1], q[0]))
    info = dict(tau_rel=r, c_max=cmax, n_tau_ok=len(ok), sweeps=it,
                path=[[q[2], q[1], q[0]] for q in res])
    return xi, r * cmax, e, und, info


# ------------------------------------------------------------------ STLSQ cell
def dic(spec, t, d=0):
    t = np.asarray(t, float)[:, None]
    ty = np.array([s[0] for s in spec])
    k, m = (np.array([s[i] for s in spec], float) for i in (1, 2))
    ex, co, si = np.exp(-k * t), np.cos(m * t), np.sin(m * t)
    if d == 0:
        P, Ee, Ec, Es = t ** k, ex, ex * co, ex * si
    else:
        P, Ee = k * t ** np.maximum(k - 1, 0), -k * ex
        Ec, Es = ex * (-k * co - m * si), ex * (-k * si + m * co)
    return np.where(ty == "p", P, np.where(ty == "e", Ee, np.where(ty == "c", Ec, Es)))


def stlsq(spec, fit, val):
    D = dic(spec, fit[0])
    s = np.linalg.norm(D, axis=0)
    keep = s > 1e-10
    spec, D, s = [q for q, k in zip(spec, keep) if k], D[:, keep] / s[keep], s[keep]
    Dv, cap = dic(spec, val[0]) / s, max(D.shape[0] - 1, 1)
    xi, thr, e, und, info = select(D, fit[1], Dv, val[1], cap, lambda p, q: lsq.rel_l2(p, q)[0], ALPHA)
    nz = np.flatnonzero(xi)
    return [spec[i] for i in nz], xi[nz] / s[nz], xi[nz], thr, e, und, info


def refine(act, xn, w, m):
    g, out = 1 + w * np.linspace(-1, 1, m), set(POLY)
    top = [i for i in np.argsort(-np.abs(xn)) if act[i][0] != "p"][:LMAX]
    for i in top:
        ty, k, mm = act[i]
        out |= {(ty, k * a, mm * b) for a in g for b in (g if ty != "e" else [1.])}
    return sorted(out)


def cls_ok(act, fam, th):
    left = TRUE[fam](th)
    if len(act) != len(left):
        return False
    for ty, k, m in act:
        j = next((j for j, (u, kk, mm) in enumerate(left) if u == ty and (
            k == kk if ty == "p" else abs(k / kk - 1) < .05 and (ty == "e" or abs(m / mm - 1) < .05))),
            None)
        if j is None:
            return False
        left.pop(j)
    return True


def stlsq_variant(Tg, parts, oracle):
    (fit, val, test), fam, th = parts, Tg["fam"], Tg["th"]
    td, out = np.linspace(Tg["a"], Tg["b"], 2001), {}
    act, xi, xn, thr, e, und, info = stlsq(spec0(fam, th, oracle), fit, val)
    for stage in ("coarse", "refined"):
        if stage == "refined":
            for w, m in REF:
                sp = refine(act, xn, w, m)
                act, xi, xn, thr, e, und, info = stlsq(add_true(sp, fam, th) if oracle else sp, fit, val)
        top = sorted(zip(act, xi), key=lambda z: -abs(z[1]))[:8]
        out[stage] = dict(n_terms=len(act), thr=thr, tau_sel=thr, tau_rel=info["tau_rel"],
                          n_tau_ok=info["n_tau_ok"], sweeps=info["sweeps"], tau_path=info["path"], val_err=e,
                          cls_ok=cls_ok(act, fam, th), underdetermined_before_cap=und, k_fit=len(fit[0]),
                          terms=[[a[0], round(float(a[1]), 4), round(float(a[2]), 4), float(c)] for a, c in top],
                          E_test=lsq.rel_l2(dic(act, test[0]) @ xi, Tg["f"](test[0]))[0],
                          E_d1=lsq.rel_l2(dic(act, td, 1) @ xi, Tg["df"](td))[0])
    return out


def stlsq_cell(Tg, parts):
    """rec["stlsq"] = {"stlsq_grid": {coarse, refined}, "stlsq_oracle": {coarse, refined}}."""
    return {f"stlsq_{v}": stlsq_variant(Tg, parts, v == "oracle") for v in VARIANTS}
