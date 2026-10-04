"""Closed-form solutions: ES1 (f1, f2), ES3 (a)-(d); sympy checks."""
import math
import numpy as np

ZETA, W0 = 0.5, 5.0
WD = math.sqrt(W0 ** 2 - ZETA ** 2)
S3 = math.sin(3.0)
COMP = ["B", "CB3", "CHEB"]


def problem(pid, eps=None):
    if pid == "a":   # -eps^2 u'' + u = 1, two layers; u in V_H(1/eps,1/eps)
        e1 = math.exp(-1 / eps)
        g = lambda t: np.exp(-t / eps) + np.exp(-(1 - t) / eps)
        tl = min(0.5, 3 * eps * math.log(1 / eps))
        return dict(a=0., b=1., co=lambda t: (1.0, 0.0, -eps * eps), f=lambda t: 1.0 + 0 * t,
                    bc=[(0., 0, 0.), (1., 0, 0.)], u=lambda t: 1 - g(t) / (1 + e1),
                    du=lambda t: (np.exp(-t / eps) - np.exp(-(1 - t) / eps)) / (eps * (1 + e1)),
                    d2u=lambda t: -g(t) / (eps * eps * (1 + e1)), gens=["H"] + COMP,
                    grids=["uniform", "shishkin_both"], prm={"lam": 1 / eps},
                    layers=[(0., tl), (1 - tl, 1.)])
    if pid == "b":   # u''+2 zeta u'+w0^2 u=0, u(0)=1, u'(0)=0; u in V_ET(zeta,wd)
        u = lambda t: np.exp(-ZETA * t) * (np.cos(WD * t) + ZETA / WD * np.sin(WD * t))
        du = lambda t: -W0 ** 2 / WD * np.exp(-ZETA * t) * np.sin(WD * t)
        return dict(a=0., b=4., co=lambda t: (W0 ** 2, 2 * ZETA, 1.0), f=lambda t: 0 * t,
                    bc=[(0., 0, 1.), (0., 1, 0.)], u=u, du=du,
                    d2u=lambda t: -2 * ZETA * du(t) - W0 ** 2 * u(t), gens=["ET"] + COMP,
                    grids=["uniform"], prm={"alpha": ZETA, "beta": WD}, layers=[])
    if pid == "c":   # u''+(1+t^2)u=f, u=sin 3t; T3 matches the solution, not the operator
        return dict(a=0., b=1., co=lambda t: (1 + t * t, 0.0, 1.0),
                    f=lambda t: (t * t - 8) * np.sin(3 * t), bc=[(0., 0, 0.), (1., 0, S3)],
                    u=lambda t: np.sin(3 * t), du=lambda t: 3 * np.cos(3 * t),
                    d2u=lambda t: -9 * np.sin(3 * t), gens=["T3", "T1"] + COMP,
                    grids=["uniform"], prm={}, layers=[])
    if pid == "d":   # u''+u=f, u=sin 3t+0.1 t^3 (outside every V_phi); T1 by operator
        return dict(a=0., b=1., co=lambda t: (1.0, 0.0, 1.0),
                    f=lambda t: -8 * np.sin(3 * t) + 0.6 * t + 0.1 * t ** 3,
                    bc=[(0., 0, 0.), (1., 0, S3 + 0.1)],
                    u=lambda t: np.sin(3 * t) + 0.1 * t ** 3,
                    du=lambda t: 3 * np.cos(3 * t) + 0.3 * t * t,
                    d2u=lambda t: -9 * np.sin(3 * t) + 0.6 * t, gens=["T1", "T3"] + COMP,
                    grids=["uniform"], prm={}, layers=[])
    raise ValueError(pid)


def es1_exact(fid, eps):
    """-eps u''+u'=1+k cos(pi t), u(0)=u(1)=0; k=0 (f1, u in V_TE) or 1 (f2)."""
    k, pi = (1.0 if fid == "f2" else 0.0), math.pi
    d = 1 + (eps * pi) ** 2
    A, B = k * eps / d, k / (pi * d)
    e1 = math.exp(-1 / eps)
    C2 = (2 * A - 1) / (1 - e1)
    C1 = -A - C2 * e1
    E = lambda t: np.exp(-(1 - t) / eps)
    u = lambda t: t + A * np.cos(pi * t) + B * np.sin(pi * t) + C1 + C2 * E(t)
    du = lambda t: 1 - A * pi * np.sin(pi * t) + B * pi * np.cos(pi * t) + C2 * E(t) / eps
    f = lambda t: 1 + k * np.cos(pi * t)
    return u, du, f


def sympy_checks():
    import sympy as sp
    t, e = sp.symbols("t epsilon", positive=True)
    d = 1 + (e * sp.pi) ** 2
    A, B, e1 = e / d, 1 / (sp.pi * d), sp.exp(-1 / e)
    C2 = (2 * A - 1) / (1 - e1)
    u = t + A * sp.cos(sp.pi * t) + B * sp.sin(sp.pi * t) - A - C2 * e1 + C2 * sp.exp(-(1 - t) / e)
    z, w0 = sp.Rational(1, 2), 5
    wd = sp.sqrt(w0 ** 2 - z ** 2)
    v = sp.exp(-z * t) * (sp.cos(wd * t) + z / wd * sp.sin(wd * t))
    S = lambda x: str(sp.simplify(x))
    # ES3 (a): same closed form as problem("a"); also the du, d2u formulas used for E_d1, E_d2
    ea = sp.exp(-1 / e)
    ga = sp.exp(-t / e) + sp.exp(-(1 - t) / e)
    ua = 1 - ga / (1 + ea)
    # ES3 (c), (d): u = sin 3t, u = sin 3t + t^3/10 with the right-hand sides of problem()
    uc = sp.sin(3 * t)
    ud = sp.sin(3 * t) + sp.Rational(1, 10) * t ** 3
    fd = -8 * sp.sin(3 * t) + sp.Rational(6, 10) * t + sp.Rational(1, 10) * t ** 3
    return {"ES1_f2_ode": S(-e * u.diff(t, 2) + u.diff(t) - 1 - sp.cos(sp.pi * t)),
            "ES1_f2_bc": [S(u.subs(t, 0)), S(u.subs(t, 1))],
            "ES3a_ode": S(-e ** 2 * ua.diff(t, 2) + ua - 1),
            "ES3a_bc": [S(ua.subs(t, 0)), S(ua.subs(t, 1))],
            "ES3a_du": S(ua.diff(t) - (sp.exp(-t / e) - sp.exp(-(1 - t) / e)) / (e * (1 + ea))),
            "ES3a_d2u": S(ua.diff(t, 2) + ga / (e ** 2 * (1 + ea))),
            "ES3a_cosh_form": S((ua - 1 + sp.cosh((t - sp.Rational(1, 2)) / e)
                                 / sp.cosh(1 / (2 * e))).rewrite(sp.exp)),
            "ES3b_ode": S(v.diff(t, 2) + 2 * z * v.diff(t) + w0 ** 2 * v),
            "ES3b_ic": [S(v.subs(t, 0) - 1), S(v.diff(t).subs(t, 0))],
            "ES3b_du": S(v.diff(t) + w0 ** 2 / wd * sp.exp(-z * t) * sp.sin(wd * t)),
            "ES3c_ode": S(uc.diff(t, 2) + (1 + t ** 2) * uc - (t ** 2 - 8) * sp.sin(3 * t)),
            "ES3c_bc": [S(uc.subs(t, 0)), S(uc.subs(t, 1) - sp.sin(3))],
            "ES3c_du_d2u": [S(uc.diff(t) - 3 * sp.cos(3 * t)),
                            S(uc.diff(t, 2) + 9 * sp.sin(3 * t))],
            "ES3d_ode": S(ud.diff(t, 2) + ud - fd),
            "ES3d_bc": [S(ud.subs(t, 0)), S(ud.subs(t, 1) - sp.sin(3) - sp.Rational(1, 10))],
            "ES3d_du_d2u": [S(ud.diff(t) - 3 * sp.cos(3 * t) - sp.Rational(3, 10) * t ** 2),
                            S(ud.diff(t, 2) + 9 * sp.sin(3 * t) - sp.Rational(6, 10) * t)]}
