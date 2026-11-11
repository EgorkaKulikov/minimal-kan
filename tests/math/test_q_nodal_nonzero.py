"""Condition (N) = eq:Q-nodal, omega_{k-1}(x_k) != 0 (lem:Q-nodal, new-kan2 sec6-qi-theory.tex).

Former q1a_n_new.py (part A symbolic, part B numeric) and q_check_n123.py.
A (sympy): D(a,u) = det(phi(a), phi'(a), phi(a+u)) satisfies D(a,0) = 0, dD/du = g(a+u),
  g|_{a=0} = W(0) K, D(0,u) = W(0) int_0^u K for E_{p,q}, tE_lambda, ET_{alpha,beta}; closed forms,
  limits p->q, lambda->0, alpha->0 and the series at u->0 (the facts the proof of lem:Q-nodal uses).
B (library vs independent numpy formula w_k = beta_k / (alpha_k + beta_k)): w_k != 0 on random grids
  with step ratio 1e3. Stored output: data/q1a_n_new.txt.
N123: u_k = w_k = 1/2 on uniform grids for reflection-invariant systems (B, T2, H22), shift invariance
  omega_{j+1}(t) = omega_j(t-h); H13 (invariant only under t -> -t) is the control where it fails.
  Stored output: data/q_check_n123.txt.
"""
import math

import numpy as np
import pytest
import sympy as sp
import torch

from minimal_kan.basis import ExpPair, ExpTrig, Hyp, MinimalSplineBasis, Poly, TExp, Trig, grid as grids

DT = torch.float64

# ---------------------------------------------------------------- A: symbolic
t, s, a = sp.symbols('t s a', real=True)
u, p, q, lam, be = sp.symbols('u p q lambda beta', positive=True)
al = sp.symbols('alpha', nonnegative=True)
FS = {'E': ((sp.exp(-p * t), sp.exp(-q * t)), (sp.exp(-p * s) - sp.exp(-q * s)) / (q - p)),
      'tE': ((t, sp.exp(-lam * t)), (1 - sp.exp(-lam * s)) / lam),
      'ET': ((sp.exp(-al * t) * sp.cos(be * t), sp.exp(-al * t) * sp.sin(be * t)),
             sp.exp(-al * s) * sp.sin(be * s) / be)}
W_EXPECTED = {'E': p * q * (p - q) * sp.exp(-t * (p + q)), 'tE': lam ** 2 * sp.exp(-lam * t),
              'ET': be * (al ** 2 + be ** 2) * sp.exp(-2 * al * t)}


@pytest.fixture(scope='module')
def sym():
    out = {}
    for nm, ((rho, sig), K) in FS.items():
        phi = sp.Matrix([1, rho, sig])
        d1 = phi.diff(t)
        D = sp.Matrix.hstack(phi.subs(t, a), d1.subs(t, a), phi.subs(t, a + u)).det()
        g = rho.diff(t).subs(t, a) * sig.diff(t).subs(t, s) - sig.diff(t).subs(t, a) * rho.diff(t).subs(t, s)
        W = sp.simplify(sp.Matrix.hstack(phi, d1, d1.diff(t)).det())
        out[nm] = dict(D=D, g=g, W=W, W0=W.subs(t, 0), K=K, D0=sp.simplify(D.subs(a, 0)))
    return out


@pytest.mark.parametrize('nm', list(FS))
def test_kernel_identities(sym, nm):
    S = sym[nm]
    assert sp.simplify(S['W'] - W_EXPECTED[nm]) == 0
    assert sp.simplify(S['D'].subs(u, 0)) == 0
    r2 = S['D'].diff(u) - S['g'].subs(s, a + u)
    assert sp.simplify(sp.expand(sp.expand_trig(sp.expand(r2)))) == 0
    rng = np.random.default_rng(0)
    for _ in range(5):  # numeric cross-check of the same identity, 30 digits
        sub = {a: rng.uniform(-2, 2), u: rng.uniform(.1, 3), p: .7, q: 2.3, lam: 1.9, al: .6, be: 2.2}
        assert abs(float(r2.subs(sub).evalf(30))) < 1e-14
    assert sp.simplify(S['g'].subs(a, 0) - S['W0'] * S['K']) == 0
    IK = sp.simplify(sp.integrate(S['K'], (s, 0, u)))
    assert sp.simplify(S['D0'] - S['W0'] * IK) == 0


def test_closed_forms_and_limits(sym):
    assert sp.simplify(sym['E']['D0'] - (p - p * sp.exp(-q * u) - q + q * sp.exp(-p * u))) == 0
    assert sp.simplify(sym['tE']['D0'] - (lam * u - 1 + sp.exp(-lam * u))) == 0
    lim_E = sp.limit(sym['E']['D0'] / (q - p), q, p)
    assert sp.simplify(lim_E - (p * u - sp.exp(p * u) + 1) * sp.exp(-p * u)) == 0
    assert sp.limit(sp.simplify(sym['tE']['D0'] / sym['tE']['W0']), lam, 0) == u ** 2 / 2
    et0 = sp.simplify((sym['ET']['D0'] / sym['ET']['W0']).subs(al, 0).rewrite(sp.cos))
    assert sp.simplify(et0 - (1 - sp.cos(be * u)) / be ** 2) == 0
    # ET: I(m pi / beta) = beta (e^{pi alpha m / beta} - cos(pi m)) e^{-pi alpha m/beta} / (alpha^2+beta^2)
    m = sp.Symbol('m')
    I_m = sp.simplify(sp.integrate(sp.exp(-al * s) * sp.sin(be * s), (s, 0, u)).subs(u, m * sp.pi / be))
    ref = ((-al * sp.sin(sp.pi * m) + be * sp.exp(sp.pi * al * m / be) - be * sp.cos(sp.pi * m))
           * sp.exp(-sp.pi * al * m / be) / (al ** 2 + be ** 2))
    assert sp.simplify(I_m - ref) == 0


@pytest.mark.parametrize('nm', list(FS))
def test_series_at_zero_starts_with_u2_over_2(sym, nm):
    ser = sp.series(sp.simplify(sym[nm]['D0'] / sym[nm]['W0']), u, 0, 3).removeO()
    assert sp.simplify(ser - u ** 2 / 2) == 0


# ---------------------------------------------------------------- B: numeric
def phis(nm, P, v):
    """phi(v), phi'(v), both times the common factor e^{-c}, c = max(0, -mu v) (mu = max decay rate);
    a common factor does not change ratios of det(phi0, phi0', .)."""
    v = np.atleast_1d(np.asarray(v, float))
    mu = {'E': P[-1], 'tE': P[0], 'ET': P[0]}[nm]
    c = np.maximum(0.0, -mu * v)
    o, z = np.exp(-c), np.zeros_like(v)
    if nm == 'E':
        p_, q_ = P
        ep, eq = np.exp(-p_ * v - c), np.exp(-q_ * v - c)
        return np.stack([o, ep, eq], -1), np.stack([z, -p_ * ep, -q_ * eq], -1)
    if nm == 'tE':
        l_, = P
        e = np.exp(-l_ * v - c)
        return np.stack([o, v * o, e], -1), np.stack([z, o, -l_ * e], -1)
    a_, b_ = P
    e = np.exp(-a_ * v - c)
    cc, sn = e * np.cos(b_ * v), e * np.sin(b_ * v)
    return np.stack([o, cc, sn], -1), np.stack([z, -a_ * cc - b_ * sn, -a_ * sn + b_ * cc], -1)


def w_formula(nm, P, xe):
    """Independent w_k = beta_k / (alpha_k + beta_k) (proof of lem:Q-nodal, step 4(a))."""
    f0, d0 = phis(nm, P, 0.0)
    det = lambda x: np.linalg.det(np.stack(np.broadcast_arrays(f0, d0, x), -1))  # noqa: E731
    hl, hr = np.diff(xe)[:-1], np.diff(xe)[1:]
    fl, dl = phis(nm, P, hl)
    fr, dr = phis(nm, P, -hr)
    bk = -det(fl) / det(dl)
    ak = det(fr) / det(dr)
    return bk / (ak + bk)


MK = {'E': lambda P: ExpPair(*P), 'tE': lambda P: TExp(*P), 'ET': lambda P: ExpTrig(*P)}


def run(nm, P, x, check=True):
    b = MinimalSplineBasis(torch.tensor(x, dtype=DT), MK[nm](P), check=check)
    n = len(x) - 1
    k = torch.arange(n + 1)
    w = b.eval(torch.tensor(x, dtype=DT))[k, k + 1].detach().numpy()
    tt = torch.linspace(x[0], x[-1], 1501, dtype=DT)
    pou = (b.eval(tt).sum(1) - 1).abs().max().item()
    return w, w_formula(nm, P, b.x_ext.numpy()), pou


def rgrid(rng, L=1.0):
    n = int(rng.integers(8, 25))
    h = np.exp(rng.uniform(0, math.log(1e3), n))
    i, j = rng.choice(n, 2, replace=False)
    h[i], h[j] = 1.0, 1e3
    x = np.concatenate([[0.], np.cumsum(h)])
    return x / x[-1] * L


PS = {'E': [(1., 2.), (2., 7.), (10., 20.), (50., 100.)], 'tE': [(1.,), (10.,), (100.,), (1000.,)],
      'ET': [(0.1, 1.), (1., 4.), (3., 12.), (0., 4.)]}
CASES = [(nm, P, cm) for nm, pl in PS.items() for P in pl for cm in ((None,) if nm != 'ET' else ('mid', 'edge'))]


@pytest.fixture(scope='module')
def sweep():
    """Same rng stream and order as q1a_n_new.py part B (so grids coincide with the stored run)."""
    rng = np.random.default_rng(2026)
    res = {}
    for nm, P, cmode in CASES:
        mw, dw, mp_ = 1e9, 0., 0.
        for g in range(20):
            x = rgrid(rng)
            if nm == 'ET':
                c = rng.uniform(.3, .99) if cmode == 'mid' else (0.999, 0.9999)[g % 2]
                x = x * c * math.pi / (P[1] * np.diff(x).max())
            w, wf, pou = run(nm, P, x)
            mw, mp_ = min(mw, np.abs(w).min()), max(mp_, pou)
            dw = max(dw, np.nanmax(np.abs(w - wf)))
        res[(nm, P, cmode)] = (mw, dw, mp_)
    return res


# stored min|w| per case (data/q1a_n_new.txt, part B)
STORED_MINW = {('E', (1., 2.), None): 1.117e-03, ('E', (2., 7.), None): 1.301e-03,
               ('E', (10., 20.), None): 3.136e-03, ('E', (50., 100.), None): 1.137e-02,
               ('tE', (1.,), None): 1.056e-03, ('tE', (10.,), None): 1.748e-03,
               ('tE', (100.,), None): 1.044e-02, ('tE', (1000.,), None): 1.193e-01,
               ('ET', (0.1, 1.), 'mid'): 7.832e-04, ('ET', (0.1, 1.), 'edge'): 3.721e-07,
               ('ET', (1., 4.), 'mid'): 3.987e-04, ('ET', (1., 4.), 'edge'): 3.602e-07,
               ('ET', (3., 12.), 'mid'): 5.367e-04, ('ET', (3., 12.), 'edge'): 3.882e-07,
               ('ET', (0., 4.), 'mid'): 7.817e-05, ('ET', (0., 4.), 'edge'): 2.467e-07}


@pytest.mark.slow
@pytest.mark.parametrize('nm,P,cmode', CASES)
def test_nodal_values_nonzero_on_rough_grids(sweep, nm, P, cmode):
    mw, dw, pou = sweep[(nm, P, cmode)]
    ref = STORED_MINW[(nm, P, cmode)]
    assert mw > 0 and abs(mw - ref) <= 2e-3 * ref, (mw, ref)  # stored value printed to 4 digits
    assert dw < 1e-8, dw          # library vs independent formula; stored max 8.2e-10
    assert pou < 1e-14, pou       # stored 1.1e-16


@pytest.mark.parametrize('al_,expected', [(0.0, 0.5), (0.5, 1.038)])
def test_et_uniform_beyond_pi(al_, expected):
    """ET(alpha,1), uniform beta h = 1.5 pi (beyond thm:S-exist(ii)): (N) still holds here
    (stored: min|w| = 0.500 for alpha = 0, 1.038 for alpha = 0.5)."""
    x = np.linspace(0, 8 * 1.5 * math.pi, 9)
    w, wf, pou = run('ET', (al_, 1.), x, check=False)
    assert abs(np.abs(w).min() - expected) < 5e-4
    assert np.nanmax(np.abs(w - wf)) < 1e-14 and pou < 1e-14


@pytest.mark.slow
def test_nodal_values_near_degenerate_parameters():
    """Red-team of q1a_n_new.py: p -> q and lambda -> 0 (check=False); min|w| as stored."""
    rng = np.random.default_rng(7)
    stored = [(('E', (1., 1.01)), 1.098e-03), (('E', (1., 1.001)), 3.315e-03),
              (('tE', (1e-2,)), 9.939e-03), (('tE', (1e-3,)), 6.180e-03)]
    for (nm, P), ref in stored:
        w, _, pou = run(nm, P, rgrid(rng), check=False)
        assert abs(np.abs(w).min() - ref) <= 2e-3 * ref, (nm, P, np.abs(w).min(), ref)
        assert pou < 1e-14


# ---------------------------------------------------------------- N1-N3 (q_check_n123.py)
FAM = {'B': Poly, 'T2': lambda: Trig(2.0), 'H22': lambda: Hyp(2.0, 2.0), 'H13': lambda: Hyp(1.0, 3.0)}
GR = {'uni': grids.uniform, 'rnd': lambda n: grids.random_perturbed(n, seed=3)}


def n123(n, g, f):
    x = GR[g](n).to(DT)
    b = MinimalSplineBasis(x, FAM[f]())
    E = b.eval(x).detach()
    k = torch.arange(n + 1)
    uu, w = E[k, k], E[k, k + 1]
    tt = torch.linspace(float(x[0]), float(x[-1]), 2001, dtype=DT)
    pou = (b.eval(tt).sum(1) - 1).abs().max().item()
    dev = torch.maximum((uu - .5).abs(), (w - .5).abs())
    out = dict(pou=pou, dev=dev.max().item(), dev0=dev[0].item(), devn=dev[-1].item(),
               minw=w.abs().min().item(), minu=uu.abs().min().item(), q1=(uu / w - 1).abs().max().item())
    if g == 'uni':
        h = float(x[1] - x[0])
        s_ = torch.linspace(float(x[1]), float(x[-1]), 2001, dtype=DT)
        A1, A0 = b.eval(s_).detach(), b.eval(s_ - h).detach()
        out['n2'] = (A1[:, 1:] - A0[:, :-1]).abs().max().item()
    return out


@pytest.mark.parametrize('n', (10, 11))
@pytest.mark.parametrize('f', ('B', 'T2', 'H22'))
def test_symmetric_systems_half_on_uniform_grid(n, f):
    r = n123(n, 'uni', f)
    assert r['pou'] < 1e-14 and r['dev'] < 1e-14 and r['q1'] < 1e-13, r   # stored dev <= 3.3e-16
    assert r['n2'] < 1e-14, r                                               # (N2) shift, stored <= 7.8e-16


@pytest.mark.parametrize('n,dev,devn,minw,n2', [(10, 3.0e-02, 3.0e-02, 0.470, 6.4e-03),
                                                (11, 2.7e-02, 2.7e-02, 0.473, 5.3e-03)])
def test_h13_control_breaks_half(n, dev, devn, minw, n2):
    """H13 is not reflection invariant about the nodes: u_k = w_k = 1/2 fails (stored values)."""
    r = n123(n, 'uni', 'H13')
    assert abs(r['dev'] - dev) < 0.051 * dev and abs(r['devn'] - devn) < 0.051 * devn, r
    assert abs(r['minw'] - minw) < 6e-4 and abs(r['minu'] - 0.5) < 6e-4, r
    assert abs(r['n2'] - n2) < 0.051 * n2, r


@pytest.mark.parametrize('n', (10, 11))
@pytest.mark.parametrize('f,minw', [('B', 0.401), ('T2', 0.400), ('H22', 0.402), ('H13', None)])
def test_random_grid_nodal_values_bounded_away_from_zero(n, f, minw):
    r = n123(n, 'rnd', f)
    assert r['pou'] < 1e-14 and r['minw'] > 0.38 and r['minu'] > 0.39, r   # stored min 0.382 / 0.398
    if minw is not None:
        assert abs(r['minw'] - minw) < 6e-4, r
        assert r['dev0'] < 1e-14 and r['devn'] < 1e-14, r  # first/last node: 1/2 (symmetric end steps)
