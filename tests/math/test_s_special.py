"""Special generating systems E_{p,q}, tE_lambda, ET_{alpha,beta}: thm:S-exist, thm:S-ident, thm:S-detune,
eq:S-coef (new-kan2 sec4-special-theory.tex). Former s_check_a.py, s_check_a2.py, s_check_a3.py
(stored together in data/s_check_a.txt) and s_check_b.py, s_check_b2.py (data/s_check_b.txt).

Part a (reference _ref/s_core.py, mpmath): link identity for T, completeness of the chain (first sign flip
  of a denominator at beta max h = pi for ET, none for EP/TE), shift invariance, conditioning of a_j.
Part a2/a3 (library minimal_kan.basis / minimal_kan.fit): exactness for solutions inside the space,
  first-order sensitivity to the shape parameter, identifiability scan, collocation vs space order.
Part b (s_core, mpmath 40..450 digits): red-team of S1-S6.
Each test rebuilds the report lines of the former script and compares them with the stored output
number by number (_stored.py), and asserts the claim explicitly.
"""
import math
import random

import mpmath as mp
import numpy as np
import pytest
from _stored import assert_lines, stored_lines
from s_core import MPSpline, cross, det3, dot, mpfam, mpnodes

A_TXT, B_TXT = 's_check_a.txt', 's_check_b.txt'
CAT = ['link', 'dk.ak', 'dk-1.ak-1', 'dk+1.ak-2']


def build(fam, par, steps, x0=0):
    x = [mp.mpf(x0)]
    for h in steps:
        x.append(x[-1] + mp.mpf(h))
    h0, hn = x[1] - x[0], x[-1] - x[-2]
    X = [x[0] - 2 * h0, x[0] - h0] + x + [x[-1] + hn, x[-1] + 2 * hn]
    phi, dphi = mpfam(fam, **par)
    return MPSpline(phi, dphi, X)


def signs(S):
    n, out = S.n, []
    for j in range(-2, n):
        out.append(mp.sign(dot(S.D[j + 4], S.Q[j + 3])))
    for k in range(n):
        out += [mp.sign(S.link(k)), mp.sign(dot(S.d(k), S.a(k))),
                mp.sign(dot(S.d(k - 1), S.a(k - 1))), mp.sign(dot(S.d(k + 1), S.a(k - 2)))]
    return out


def first_diff(a, b, n):
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return 'D.Q' if i < n + 2 else CAT[(i - n - 2) % 4]
    return None


def boundary(fam, par, shape, smax=3.5):
    ref = signs(build(fam, par, [0.02 * g for g in shape]))
    ok = lambda s: signs(build(fam, par, [s * g for g in shape])) == ref  # noqa: E731
    prev, s = 0.02, 0.05
    while s <= smax:
        if not ok(s):
            lo, hi = prev, s
            for _ in range(30):
                m = (lo + hi) / 2
                lo, hi = (m, hi) if ok(m) else (lo, m)
            S = build(fam, par, [hi * 1.0000001 * g for g in shape])
            return hi, first_diff(signs(S), ref, len(shape))
        prev, s = s, s + 0.05
    return None, None


def a_shapes(rnd):
    shapes = [[1.0] * 6] + [[rnd.uniform(1, 3) for _ in range(6)] for _ in range(11)]
    return [[g / max(sh) for g in sh] for sh in shapes]


def test_trig_link_closed_form():
    with mp.workdps(80):
        got = [f"h={h}: ratio={mp.nstr(build('T', {'g': 1}, [h] * 6).link(2) / (-8 * mp.sin(h / 2) ** 3 / mp.cos(h / 2)), 12)}"
               for h in (0.5, 1.0, 2.0, 3.0)]
    assert got == stored_lines(A_TXT, '== T check', '==')


@pytest.mark.slow
def test_et_chain_complete_up_to_beta_h_pi():
    """thm:S-exist(ii),(iii): along a scaled grid the first sign flip of any denominator of eq:aN occurs at
    beta max h = pi exactly (a D.Q denominator, i.e. D_k = 0), for alpha = 0, 0.5, 2 and 12 grid shapes."""
    rnd = random.Random(1)
    shapes = a_shapes(rnd)
    got = []
    with mp.workdps(80):
        for al in (0.0, 0.5, 2.0):
            rows = []
            for sh in shapes:
                s, cat = boundary('ET', {'al': al, 'be': 1}, sh)
                hm = max(s * g for g in sh)
                assert abs(hm - math.pi) < 1e-6 and cat == 'D.Q', (al, hm, cat)
                pair = max(s * (sh[i] + sh[i + 1]) / 2 for i in range(len(sh) - 1))
                rows.append(f'{float(hm):.6f}/{float(pair):.4f}/{cat}')
            got += [f'alpha={al}: beta*max h / beta*max pair-mean / first flipped:', '  ' + '; '.join(rows)]
    assert_lines(got, stored_lines(A_TXT, '== S1-a ET', '=='))


def test_ep_te_chain_complete_on_any_grid():
    """thm:S-exist(i): signs of all denominators on 60 log-uniform grids (step ratio up to 2e3, steps up to
    20/30) equal those on a tiny scale."""
    rnd = random.Random(1)
    a_shapes(rnd)   # same random stream as the former script
    got = []
    with mp.workdps(80):
        for fam, par, hmax in (('EP', {'p': 1, 'q': 2.5}, 20.0), ('TE', {'lam': 1}, 30.0)):
            bad, zs = 0, []
            for _ in range(60):
                sh = [float(np.exp(rnd.uniform(np.log(1e-2), np.log(hmax)))) for _ in range(6)]
                ref = signs(build(fam, par, [g * 1e-3 / max(sh) for g in sh]))
                bad += signs(build(fam, par, sh)) != ref
                zs.append(max(sh) / min(sh))
            assert bad == 0
            got.append(f'{fam}: grids=60 mismatches={bad} max step ratio={max(zs):.1e}')
    assert_lines(got, stored_lines(A_TXT, '== S1-a EP', '=='))


def test_shift_invariance():
    """omega_j(t + c; phi, X + c) = omega_j(t; phi, X) (shift remark after thm:S-exist)."""
    got = []
    with mp.workdps(80):
        for fam, par in (('EP', {'p': 1, 'q': 3}), ('TE', {'lam': 7}), ('ET', {'al': 1, 'be': 4})):
            st = [0.2, 0.35, 0.15, 0.3, 0.25, 0.2]
            S0, S1 = build(fam, par, st), build(fam, par, st, x0=0.7)
            d = 0
            for k in range(6):
                for th in (0.1, 0.5, 0.9):
                    t0 = S0.X[k + 2] + th * mp.mpf(st[k])
                    w0, w1 = S0.local(k, t0), S1.local(k, t0 + mp.mpf('0.7'))
                    d = max(d, max(abs(a - b) for a, b in zip(w0, w1)))
            assert d < 1e-14   # float steps 0.7 + st: the difference is the float rounding of the nodes
            got.append(f'{fam}: {mp.nstr(d, 3)}')
    assert_lines(got, stored_lines(A_TXT, '== S1-b', '=='), floor=1e-15)


def test_chain_matrix_conditioning():
    """eq:S-coef: the rows a_j form a well-conditioned (n+2) x 3 matrix (alpha recoverable from c)."""
    got = []
    with mp.workdps(80):
        for fam, par in (('TE', {'lam': 1}), ('TE', {'lam': 10}), ('TE', {'lam': 50}),
                         ('EP', {'p': 1, 'q': 3}), ('EP', {'p': 5, 'q': 10}), ('ET', {'al': 1, 'be': 6})):
            S = build(fam, par, [1 / 16] * 16)
            A = np.array([[float(v) for v in S.a(j)] for j in range(-2, 16)])
            As = A / np.linalg.norm(A, axis=0)
            got.append(f'{fam}{par}: {np.linalg.cond(A):.2e} / {np.linalg.cond(As):.2e}')
    assert_lines(got, [s for s in stored_lines(A_TXT, '== S2-b', '#') if s])


# ------------------------------------------------------------------ part a2/a3 (library)
torch = pytest.importorskip('torch')
from minimal_kan.basis import ExpPair, ExpTrig, Hyp, MinimalSplineBasis as MSB, Poly, TExp, Trig  # noqa: E402
from minimal_kan.basis.grid import shishkin_right, uniform  # noqa: E402
from minimal_kan.fit.lsq import Reflected, design, evaluate, fit_edge, solve_linear_ode  # noqa: E402

pi = math.pi
NS, EPS = [8, 16, 32, 64], [1e-1, 1e-2, 1e-3, 1e-4]
TS = np.linspace(0, 1, 2001)


def a2_stored(sec):
    lines = stored_lines(A_TXT, '######## s_check_a2.py', '########')
    i = next(k for k, s in enumerate(lines) if s.startswith(sec))
    out = []
    for s in lines[i + 1:]:
        if s.startswith('==') or not s:
            break
        out.append(s)
    return out


def u1(t, e):
    return t - (np.exp((t - 1) / e) - np.exp(-1 / e)) / (1 - np.exp(-1 / e))


def u2(t, e):
    A, B = e / (1 + (e * pi) ** 2), 1 / (pi * (1 + (e * pi) ** 2))
    C2 = (2 * A - 1) / (1 - np.exp(-1 / e))
    C1 = -(1 - A) - C2
    return t + A * np.cos(pi * t) + B * np.sin(pi * t) + C1 + C2 * np.exp((t - 1) / e)


F = {'f=1': (lambda t: torch.ones_like(t), u1), 'f=cos+1': (lambda t: torch.cos(pi * t) + 1, u2)}


def method(name, n, e):
    if name.startswith('TE'):
        x = uniform(n).numpy()
        bl = Reflected(MSB(uniform(n), TExp(1 / e), check=False), 0, 1)
        th = 0.6 if name == 'TE.4s' else 0.4
        return bl, np.concatenate([x, x[:-1] + th / n])
    x = (uniform(n) if name == 'B.uni' else shishkin_right(n, e)).numpy()
    return MSB(torch.tensor(x, dtype=torch.float64), Poly(), check=False), (x[:-1] + x[1:]) / 2


def s3a_row(fn, m, e):
    ff, ue = F[fn]
    ts = np.unique(np.concatenate([np.linspace(0, 1, 4001), 1 - 6 * e * np.linspace(0, 1, 2001)]))
    ts = ts[ts >= 0]
    lay = ts >= 1 - 6 * e
    row, eo, rel = [], [], []
    for n in NS:
        bl, colp = method(m, n, e)
        r = solve_linear_ode(bl, lambda t: (0.0, 1.0, -e), ff, colp, [(0.0, 0, 0.0), (1.0, 0, 0.0)])
        d = evaluate(bl, r['coeffs'], ts) - ue(ts, e)
        eo.append(np.abs(d[~lay]).max())
        rel.append(np.linalg.norm(d) / np.linalg.norm(ue(ts, e)))
        row.append(f"{rel[-1]:.1e}/{eo[-1]:.1e}/{np.abs(d[lay]).max():.1e}")
    od = [math.log2(eo[i] / eo[i + 1]) if eo[i + 1] > 0 else 0 for i in range(3)]
    return f"{fn} {m} eps={e:g}: " + ' '.join(row) + "  ord_out=" + ','.join(f'{o:.2f}' for o in od), rel


@pytest.mark.slow
def test_s3a_te_exact_for_f1_and_uniform_in_eps():
    """-eps u'' + u' = f on [0,1]: for f = 1 the solution lies in V_tE(1/eps) (reflected) and collocation
    is exact to rounding for every eps; for f = cos+1 the TE error is first order uniformly in eps, while
    B on a uniform grid blows up as eps -> 0 (S3-a)."""
    got = []
    for fn in F:
        for m in ('TE.4s', 'TE.4t', 'B.uni', 'B.shk'):
            for e in EPS:
                line, rel = s3a_row(fn, m, e)
                if m.startswith('TE') and fn == 'f=1':
                    assert max(rel) < 1e-12, line
                got.append(line)
    ref = [s for s in stored_lines(A_TXT, '######## s_check_a2.py', '== S3-b') if s and not s.startswith('==')]
    # ord_out of the exact TE f=1 rows is log2 of ratios of rounding errors: masked
    mask = lambda s: s.split('  ord_out=')[0] if s.startswith('f=1 TE') else s  # noqa: E731
    assert_lines([mask(s) for s in got], [mask(s) for s in ref], floor=1e-12)


class Sh:
    def __init__(s, b, c):
        s.b, s.c = b, c
    n_basis = property(lambda s: s.b.n_basis)

    def eval(s, t, deriv=0):
        return s.b.eval(torch.as_tensor(t) - s.c, deriv)


def test_s3b_s3c_exact_inside_space():
    """S3-b: -eps^2 u'' + u = 1 with H(1/eps) centred at 1/2; S3-c: ET(1,6) for u'' + 2a u' + (a^2+b^2) u
    = a^2 + b^2. The solutions lie in the space; collocation reproduces them to rounding."""
    got = []
    for e in (1e-1, 1e-2, 3e-3):
        bl = Sh(MSB(uniform(16, -0.5, 0.5), Hyp(1 / e, 1 / e), check=False), 0.5)
        x = uniform(16).numpy()
        colp = np.concatenate([x, (x[:-1] + x[1:]) / 2])
        r = solve_linear_ode(bl, lambda t: (1.0, 0.0, -e * e), lambda t: torch.ones_like(t), colp,
                             [(0.0, 0, 0.0), (1.0, 0, 0.0)])
        s = np.abs(TS - 0.5) / e
        ue = 1 - np.exp(s - 0.5 / e) * (1 + np.exp(-2 * s)) / (1 + np.exp(-1 / e))
        err = np.abs(evaluate(bl, r['coeffs'], TS) - ue).max()
        assert err < 1e-13
        got.append(f"eps={e:g}: {err:.2e} cond={r['cond']:.1e}")
    assert_lines(got, a2_stored('== S3-b'), floor=1e-13)
    a, b = 1.0, 6.0
    c2 = (math.cos(b) - math.exp(a)) / math.sin(b)
    bl = MSB(uniform(16), ExpTrig(a, b), check=False)
    x = uniform(16).numpy()
    r = solve_linear_ode(bl, lambda t: (a * a + b * b, 2 * a, 1.0), lambda t: torch.full_like(t, a * a + b * b),
                         np.concatenate([x, x[:-1] + 0.4 / 16]), [(0.0, 0, 0.0), (1.0, 0, 0.0)])
    ue = 1 + np.exp(-a * TS) * (-np.cos(b * TS) + c2 * np.sin(b * TS))
    assert np.abs(evaluate(bl, r['coeffs'], TS) - ue).max() < 1e-12   # stored 2.84e-14


def test_s4a_detuning_first_order():
    """thm:S-detune(b),(c): dist(f, S_theta(1+delta)) is linear in delta with a positive coefficient,
    and zero at delta = 0."""
    cases = {'TE lam*=5': (lambda d: TExp(5 * (1 + d)), 1 + TS + np.exp(-5 * TS)),
             'ET alpha*=1 (beta=6)': (lambda d: ExpTrig(1 + d, 6.0), 1 + np.exp(-TS) * (np.cos(6 * TS) + np.sin(6 * TS))),
             'ET beta*=6 (alpha=1)': (lambda d: ExpTrig(1.0, 6 * (1 + d)), 1 + np.exp(-TS) * (np.cos(6 * TS) + np.sin(6 * TS)))}
    got = []
    for k, (g, f) in cases.items():
        es = [fit_edge(MSB(uniform(16), g(d), check=False), TS, f)[1] / np.linalg.norm(f) for d in (1e-1, 1e-2, 1e-3, 1e-4, 0.0)]
        slopes = [math.log10(es[i] / es[i + 1]) for i in range(3)]
        assert es[-1] < 1e-14 and all(abs(s_ - 1) < 0.03 for s_ in slopes), (k, es)
        got.append(f"{k}: " + ' '.join(f'{v:.2e}' for v in es) + '  slopes ' + ','.join(f'{v:.2f}' for v in slopes))
    assert_lines(got, a2_stored('== S4-a'), floor=1e-14)


def test_s6a_two_layer_exact_products():
    """S6-a: [2,2R,1] network with exact first-layer edges (LSQ in V_phi, n=8) and B second layer (n=4)
    represents f(x) g(y) = ((f+g)^2 - (f-g)^2)/4 to rounding."""
    def edge(gen, fx, refl=False):
        bb = MSB(uniform(8), gen, check=False)
        bb = Reflected(bb, 0, 1) if refl else bb
        xs = np.linspace(0, 1, 801)
        c, _ = fit_edge(bb, xs, fx(xs))
        return lambda s: evaluate(bb, c, s)
    g1 = np.linspace(0, 1, 41)
    X, Y = [v.ravel() for v in np.meshgrid(g1, g1)]
    ep, k, w = 0.02, 2.0, 2 * pi
    tg = {'T1 e^{-4y}sin2x': [(edge(Trig(2.0), lambda s: np.sin(2 * s)), edge(TExp(4.0), lambda s: np.exp(-4 * s)))],
          'T2 sin(pi x)sin(pi y)': [(edge(Trig(pi), lambda s: np.sin(pi * s)), edge(Trig(pi), lambda s: np.sin(pi * s)))],
          'T3 e^{-(1-x)/0.02}sin(pi y)': [(edge(TExp(1 / ep), lambda s: np.exp(-(1 - s) / ep), True),
                                           edge(Trig(pi), lambda s: np.sin(pi * s)))],
          'T4 e^{-kx}cos(wy-kx), R=2': [(edge(ExpTrig(k, k), lambda s: np.exp(-k * s) * np.cos(k * s)), edge(Trig(w), lambda s: np.cos(w * s))),
                                         (edge(ExpTrig(k, k), lambda s: np.exp(-k * s) * np.sin(k * s)), edge(Trig(w), lambda s: np.sin(w * s)))]}
    ex = {'T1 e^{-4y}sin2x': np.exp(-4 * Y) * np.sin(2 * X), 'T2 sin(pi x)sin(pi y)': np.sin(pi * X) * np.sin(pi * Y),
          'T3 e^{-(1-x)/0.02}sin(pi y)': np.exp(-(1 - X) / ep) * np.sin(pi * Y),
          'T4 e^{-kx}cos(wy-kx), R=2': np.exp(-k * X) * np.cos(w * Y - k * X)}
    got = []
    for name, pairs in tg.items():
        cols = []
        for fx, gy in pairs:
            for sg in (1, -1):
                hv = fx(X) + sg * gy(Y)
                lo, hi = hv.min() - 0.1, hv.max() + 0.1
                cols.append(design(MSB(uniform(4, lo, hi), Poly(), check=False), hv))
        A = np.hstack(cols)
        c, *_ = np.linalg.lstsq(A, ex[name], rcond=None)
        err = np.abs(A @ c - ex[name]).max() / np.abs(ex[name]).max()
        assert err < 1e-13
        got.append(f"{name}: width={2 * len(pairs)} max|err|/max|f| = {err:.2e}")
    assert_lines(got, a2_stored('== S6-a'), floor=1e-13)


@pytest.mark.slow
def test_s3a_order_one_comes_from_collocation():
    """S3-a(ii): the best approximation in the TE space has order 2..3, single-point collocation order 1,
    two-point collocation order 2: the order-1 loss is a property of the collocation, not of the space."""
    ts = np.linspace(0, 1, 4001)
    got = []
    for e in (1e-1, 1e-2, 1e-4):
        for lab in ('best', 'col.4', 'col.6', 'col2pt'):
            row = []
            for n in (8, 16, 32, 64):
                bl = Reflected(MSB(uniform(n), TExp(1 / e), check=False), 0, 1)
                x = uniform(n).numpy()
                h = 1 / n
                if lab == 'best':
                    c, _ = fit_edge(bl, ts, u2(ts, e))
                else:
                    colp = (np.concatenate([x[:-1] + 0.25 * h, x[:-1] + 0.75 * h]) if lab == 'col2pt'
                            else x[:-1] + (0.4 if lab == 'col.4' else 0.6) * h)
                    c = solve_linear_ode(bl, lambda t: (0.0, 1.0, -e), F['f=cos+1'][0], colp,
                                         [(0.0, 0, 0.0), (1.0, 0, 0.0)])['coeffs']
                d = evaluate(bl, c, ts) - u2(ts, e)
                row.append(np.linalg.norm(d) / np.linalg.norm(u2(ts, e)))
            order = math.log2(row[-2] / row[-1])
            assert abs(order - {'best': (3.0 if e == 1e-1 else 2.9 if e == 1e-2 else 2.0), 'col.4': 1.0,
                                'col.6': 1.0, 'col2pt': 2.0}[lab]) < 0.15, (e, lab, order)
            got.append(f"eps={e:g} {lab}: " + ' '.join(f'{v:.2e}' for v in row) + '  ord ' +
                       ','.join(f'{math.log2(row[i] / row[i + 1]):.2f}' for i in range(3)))
    assert_lines(got, [s for s in stored_lines(A_TXT, '== S3-a(ii)', '==')])


def test_s2a_identifiability_scan():
    """thm:S-ident: f in V_theta* is in S_theta(X) only at theta = theta* (n = 16); with very few cells the
    distance is still zero only at theta* (n = 2, 4)."""
    ts = np.linspace(0, 1, 4001)
    d = lambda gen, f: fit_edge(MSB(uniform(16), gen, check=False), ts, f)[1] / np.linalg.norm(f)  # noqa: E731
    f = 1 + ts + np.exp(-5 * ts)
    te = {lv: d(TExp(lv), f) for lv in (1, 3, 4.5, 5, 5.5, 8, 20)}
    f = 1 + np.exp(-ts) * (np.cos(6 * ts) + np.sin(6 * ts))
    et = {ab: d(ExpTrig(*ab), f) for ab in ((1, 6), (0, 6), (1, 5), (2, 6), (1, 12))}
    f = 1 + np.exp(-2 * ts) + 3 * np.exp(-7 * ts)
    ep = {pq: d(ExpPair(*pq), f) for pq in ((2, 7), (1, 7), (2, 6), (2, 14), (3, 7))}
    for tab, star in ((te, 5), (et, (1, 6)), (ep, (2, 7))):
        assert tab[star] < 1e-14 and min(v for k_, v in tab.items() if k_ != star) > 1e-6
    got = ['TE, f in V_TE(5): ' + ' '.join(f'{k_}:{v:.1e}' for k_, v in te.items()),
           'ET, f in V_ET(1,6): ' + ' '.join(f'({a},{b}):{v:.1e}' for (a, b), v in et.items()),
           'EP, f in V_EP(2,7): ' + ' '.join(f'({p},{q}):{v:.1e}' for (p, q), v in ep.items())]
    for n in (2, 4):
        vals = {lv: fit_edge(MSB(uniform(n), TExp(lv), check=False), ts, 1 + ts + np.exp(-5 * ts))[1] for lv in (3, 5, 8)}
        assert vals[5] < 1e-12 and min(vals[3], vals[8]) > 1e-2
        got.append(f'TE n={n}: ' + ' '.join(f'{lv}:{v:.1e}' for lv, v in vals.items()))
    assert_lines(got, [s for s in stored_lines(A_TXT, '== S2-a scan') if s], floor=1e-12)


# ------------------------------------------------------------------ part b (red-team, s_core)
def rgrid(rnd, n, lo, hi):
    x = [0.0]
    for _ in range(n):
        x.append(x[-1] + 10 ** rnd.uniform(lo, hi))
    return x


def G(spl, i):
    return det3(spl.d(i - 1), spl.d(i), spl.d(i + 1))


def Dl(spl, i):
    return cross(spl.d(i), spl.d(i + 1))[0]


def loc(spl, k, v):
    d, a = spl.d, spl.a
    wk = dot(d(k), v) / dot(d(k), a(k))
    wk1 = dot(d(k - 1), v) / dot(d(k - 1), a(k - 1)) - dot(d(k - 1), a(k)) / dot(d(k - 1), a(k - 1)) * wk
    return (dot(d(k + 1), v) / dot(d(k + 1), a(k - 2)), wk1, wk)


def row(spl, t, vf):
    x = spl.X[2:spl.n + 3]
    k = max(0, min(spl.n - 1, max(i for i in range(spl.n + 1) if x[i] <= t)))
    r = [mp.mpf(0)] * (spl.n + 2)
    w = loc(spl, k, vf(t))
    for m in range(3):
        r[k - 2 + m + 2] = w[m]
    return r


def chain(fam, par, grids_):
    phi, dphi = mpfam(fam, **par)
    bad, idm = 0, 0
    for x in grids_:
        spl = MPSpline(phi, dphi, mpnodes(x))
        n = spl.n
        Gs = [G(spl, i) for i in range(n + 1)]
        Ds = [Dl(spl, i) for i in range(-1, n + 1)]
        if 0 in Gs + Ds or len({mp.sign(g) for g in Gs}) > 1 or len({mp.sign(g) for g in Ds}) > 1:
            bad += 1
        for k in range(n):
            lk = spl.link(k)
            idm = max(idm, abs(lk - Gs[k] * Gs[k + 1] / (Ds[k] * Ds[k + 1] * Ds[k + 2])) / abs(lk))
    return bad, float(idm)


def b_stored(sec):
    return stored_lines(B_TXT, sec, '==')


@pytest.fixture(scope='module')
def red_team():
    """Runs s_check_b.py R1-R4 in order (one random stream, seed 7) and returns the report lines."""
    rnd = random.Random(7)
    out = {}
    with mp.workdps(450):
        lines = []
        for fam, par, hi in [('EP', dict(p=1, q=2.5), 1.48), ('EP', dict(p=0.2, q=7), 1.0),
                             ('TE', dict(lam=1), 1.48), ('TE', dict(lam=20), 0.5)]:
            gr = [rgrid(rnd, 6, -3, hi) for _ in range(150)]
            bad, idm = chain(fam, par, gr)
            lines.append(f'{fam} {par} maxstep={10 ** hi:.1f} bad={bad} id={idm:.1e}')
        out['R1'] = lines
    with mp.workdps(60):
        lines = []
        for al in [0, 0.5]:
            phi, dphi = mpfam('ET', al=al, be=1)
            spl = MPSpline(phi, dphi, mpnodes([1.5 * mp.pi * i for i in range(7)]))
            L = [abs(spl.link(k)) for k in range(spl.n)]
            gs = {int(mp.sign(G(spl, i))) for i in range(spl.n + 1)}
            lines.append(f'alpha={al:g} min|link|={float(min(L)):.3e} G-signs {gs}')
        for al in [0, 0.5, 2]:
            gr = []
            for _ in range(150):
                x = rgrid(rnd, 6, -3, 0)
                s = 0.999 * float(mp.pi) / max(x[i + 1] - x[i] for i in range(6))
                gr.append([v * s for v in x])
            bad, idm = chain('ET', dict(al=al, be=1), gr)
            lines.append(f'ET alpha={al:g} beta*maxh<pi, ratio<=1e3: bad={bad} id={idm:.1e}')
        out['R2'] = lines
        E = mp.exp

        def smin(ph, f):
            M = mp.matrix([[1, ph(t)[1], ph(t)[2], f(t)] for t in mp.linspace(0.3, 0.6, 12)])
            for j in range(4):
                M[:, j] = M[:, j] / mp.norm(M[:, j])
            s = mp.svd_r(M, compute_uv=False)
            return float(min(s) / max(s))
        C = [('EP*', 'EP', dict(p=1, q=2.5), lambda t: .3 + .7 * E(-t) - .4 * E(-2.5 * t)), ('EP swap', 'EP', dict(p=2.5, q=1), None),
             ('EP p=1.1', 'EP', dict(p=1.1, q=2.5), None), ('EP c1=0,p=1.7', 'EP', dict(p=1.7, q=2.5), lambda t: .3 - .4 * E(-2.5 * t)),
             ('TE*', 'TE', dict(lam=3), lambda t: 1 + 2 * t - E(-3 * t)), ('TE lam=3.3', 'TE', dict(lam=3.3), None),
             ('TE c2=0,lam=7', 'TE', dict(lam=7), lambda t: 1 + 2 * t),
             ('ET*', 'ET', dict(al=.5, be=6), lambda t: 1 + E(-.5 * t) * (mp.cos(6 * t) + .3 * mp.sin(6 * t))),
             ('ET be=-6', 'ET', dict(al=.5, be=-6), None), ('ET be=6.3', 'ET', dict(al=.5, be=6.3), None),
             ('ET al=.6', 'ET', dict(al=.6, be=6), None)]
        lines, fc = [], None
        for name, fam, par, f in C:
            fc = f or fc
            lines.append('%-14s %.2e' % (name, smin(mpfam(fam, **par)[0], fc)))
        out['R3'] = lines
        al3 = (mp.mpf('0.3'), mp.mpf(-1.2), mp.mpf('0.8'))
        lines = []
        for fam, par in [('EP', dict(p=1, q=3)), ('TE', dict(lam=4)), ('ET', dict(al=1, be=1))]:
            phi, dphi = mpfam(fam, **par)
            spl = MPSpline(phi, dphi, mpnodes(rgrid(rnd, 7, -1, 0.45)))
            c = [dot(al3, spl.a(j)) for j in range(-2, spl.n)]
            xs = spl.X[2:spl.n + 3]
            e = max(abs(sum(u * v for u, v in zip(row(spl, t, phi), c)) - dot(al3, phi(t)))
                    for t in [xs[0] + rnd.random() * (xs[-1] - xs[0]) for _ in range(40)])
            A = mp.matrix([list(spl.a(j)) for j in range(-2, spl.n)])
            ar = mp.qr_solve(A, mp.matrix(c))[0]
            lines.append(f"{fam} repr={float(e):.1e} alpha_err={float(max(abs(ar[i] - al3[i]) for i in range(3))):.1e} "
                         f"cond={np.linalg.cond(np.array(A.tolist(), float)):.1e}")
        out['R4'] = lines
    return out


@pytest.mark.slow
def test_r1_ep_te_chain_identity_at_450_digits(red_team):
    """thm:S-exist(i): no zero / sign change of Delta_i, G_k on 150 grids (steps 1e-3..30) and the identity
    link_k = G_k G_{k+1} / (D_k D_{k+1} D_{k+2}) (eq:C-detAN) holds exactly at 450 digits."""
    assert all(' bad=0 ' in s for s in red_team['R1'])
    assert_lines(red_team['R1'], b_stored('== R1'), floor=0.0)


@pytest.mark.slow
def test_r2_et_beyond_and_below_pi(red_team):
    """beta h = 1.5 pi: link stays nonzero (alpha=0: 4, alpha=0.5: 5.0e-10), G has one sign; below pi with
    step ratio 1e3 no zero / sign change and the link identity holds to 60 digits."""
    assert all(' bad=0 ' in s for s in red_team['R2'][2:])
    assert_lines(red_team['R2'], b_stored('== R2'), floor=1e-50)


@pytest.mark.slow
def test_r3_identifiability_rank(red_team):
    """thm:S-ident: [1, rho_theta, sigma_theta, f] has rank 3 (sigma_min/sigma_max ~ 1e-62 at 60 digits) only
    at the true parameter or for the degenerate coefficient cases; a detuned parameter gives rank 4."""
    vals = {s[:14].strip(): float(s[14:]) for s in red_team['R3']}
    for k_ in ('EP*', 'EP swap', 'EP c1=0,p=1.7', 'TE*', 'TE c2=0,lam=7', 'ET*', 'ET be=-6'):
        assert vals[k_] < 1e-55, (k_, vals[k_])
    for k_ in ('EP p=1.1', 'TE lam=3.3', 'ET be=6.3', 'ET al=.6'):
        assert vals[k_] > 1e-6, (k_, vals[k_])
    assert_lines(red_team['R3'], b_stored('== R3'), floor=1e-55)


@pytest.mark.slow
def test_r4_coefficients_from_chain(red_team):
    """eq:S-coef: c_j = alpha^T a_j reproduces alpha^T phi, and alpha is recovered from c."""
    for s in red_team['R4']:
        assert float(s.split('repr=')[1].split()[0]) < 1e-50 and float(s.split('alpha_err=')[1].split()[0]) < 1e-50
    assert_lines(red_team['R4'], [s for s in b_stored('== R4')], floor=1e-50)


def mat(spl, ts, vf):
    return np.array([[float(v) for v in row(spl, mp.mpf(t), vf)] for t in ts])


@pytest.fixture(scope='module')
def red_team2():
    """Runs s_check_b2.py R5-R7 (random seed 11, mp 40 digits)."""
    rnd = random.Random(11)
    out = {}
    S_, Ch = mp.sinh, mp.cosh
    with mp.workdps(40):
        lines = []
        for eps in [0.1, 0.02]:
            k = mp.mpf(1) / eps
            ph = lambda t: (1, S_(k * (t - .5)), Ch(k * (t - .5)))  # noqa: E731
            dph = lambda t: (0, k * Ch(k * (t - .5)), k * S_(k * (t - .5)))  # noqa: E731
            d2 = lambda t: (0, k * k * S_(k * (t - .5)), k * k * Ch(k * (t - .5)))  # noqa: E731
            x = [i / 8 for i in range(9)]
            spl = MPSpline(ph, dph, mpnodes(x))
            ts = sorted(x + [(x[i] + x[i + 1]) / 2 for i in range(8)])
            us = lambda t: 1 - np.cosh((t - .5) / eps) / np.cosh(.5 / eps)  # noqa: E731
            L = -eps ** 2 * mat(spl, ts, d2) + mat(spl, ts, ph)
            B = mat(spl, [0, 1], ph)
            tt = np.linspace(0, 1, 201)
            V = mat(spl, tt, ph)
            for name, idx in [('full', range(len(ts))), ('3 rows', [3, 8, 13])]:
                A = np.vstack([L[list(idx)], B])
                b = np.r_[np.ones(len(idx)), 0, 0]
                c = np.linalg.lstsq(A, b, rcond=None)[0]
                lines.append('eps=%g %-6s rank=%d/%d resid=%.1e err=%.1e' % (
                    eps, name, np.linalg.matrix_rank(A), A.shape[1], np.linalg.norm(A @ c - b), abs(V @ c - us(tt)).max()))
        out['R5'] = lines
        tt = np.linspace(0, 1, 401)
        f = 0.5 + tt - np.exp(-5 * tt)
        df = tt * np.exp(-5 * tt)

        def dist(lam, n, g):
            phi, dphi = mpfam('TE', lam=lam)
            V = mat(MPSpline(phi, dphi, mpnodes([i / n for i in range(n + 1)])), tt, phi)
            return np.linalg.norm(V @ np.linalg.lstsq(V, g, rcond=None)[0] - g) / np.linalg.norm(f)
        lines = []
        for n in [4, 8, 16]:
            pred = 5 * dist(5, n, df)
            for dl in [1e-2, 1e-3, 1e-4]:
                D = dist(5 * (1 + dl), n, f)
                lines.append('n=%2d delta=%.0e dist=%.3e dist/|d|=%.4e pred=%.4e upper=%.4e' % (
                    n, dl, D, D / dl, pred, 5 * np.linalg.norm(df) / np.linalg.norm(f)))
        out['R6'] = lines
        fx = MPSpline(*mpfam('EP', p=1, q=3), mpnodes(rgrid(rnd, 6, -1, 0)))
        gy = MPSpline(*mpfam('ET', al=.5, be=2), mpnodes(sorted([0] + [rnd.random() for _ in range(5)] + [1.0])))
        af = (mp.mpf(.2), mp.mpf(1), mp.mpf(-.5))
        ag = (mp.mpf(-.1), mp.mpf(.7), mp.mpf(.4))
        cf = [dot(af, fx.a(j)) for j in range(-2, fx.n)]
        cg = [dot(ag, gy.a(j)) for j in range(-2, gy.n)]
        X1 = float(fx.X[fx.n + 2])
        ev = lambda spl, c, t, ph: sum(u * v for u, v in zip(row(spl, t, ph), c))  # noqa: E731
        pf, pg = mpfam('EP', p=1, q=3)[0], mpfam('ET', al=.5, be=2)[0]
        pts = [(mp.mpf(rnd.random() * X1), mp.mpf(rnd.random())) for _ in range(30)]
        Z = [ev(fx, cf, x, pf) + s * ev(gy, cg, y, pg) for x, y in pts for s in (1, -1)]
        lo, hi = min(Z), max(Z)
        lines = []
        for name, (a, b) in [('cover', (lo - .1, hi + .1)), ('clip', (lo / 2, hi / 2))]:
            zb = MPSpline(*mpfam('B'), mpnodes(sorted([float(a), float(b)] + [float(a + (b - a) * rnd.random()) for _ in range(3)])))
            cb = [dot((0, 0, mp.mpf(1) / 4), zb.a(j)) for j in range(-2, zb.n)]
            sq = lambda z: ev(zb, cb, min(max(z, zb.X[2]), zb.X[zb.n + 2]), mpfam('B')[0])  # noqa: E731
            err = max(abs(sq(ev(fx, cf, x, pf) + ev(gy, cg, y, pg)) - sq(ev(fx, cf, x, pf) - ev(gy, cg, y, pg))
                          - dot(af, pf(x)) * dot(ag, pg(y))) for x, y in pts)
            lines.append('%-5s segment=[%.2f,%.2f] image=[%.2f,%.2f] max|net-fg|=%.1e' % (
                name, float(a), float(b), float(lo), float(hi), float(err)))
        out['R7'] = lines
    return out


@pytest.mark.slow
def test_r5_collocation_needs_all_rows(red_team2):
    """S3-c(i): with nodes + midpoints the H(1/eps) collocation has full rank and is exact; three rows only
    leave the system rank-deficient (rank 5/10) and the error O(1)."""
    r = red_team2['R5']
    assert all('rank=10/10' in s and float(s.split('err=')[1]) < 1e-13 for s in r if ' full ' in s)
    assert all('rank=5/10' in s and float(s.split('err=')[1]) > 0.5 for s in r if '3 rows' in s)
    assert_lines(r, b_stored('== R5'), floor=1e-13)


@pytest.mark.slow
def test_r6_detuning_coefficient(red_team2):
    """thm:S-detune(b): dist / |delta| -> |theta*| dist(d_theta f, S_theta*) (= pred) and is far below the
    crude bound (a) (= upper)."""
    for s in red_team2['R6']:
        ratio, pred = float(s.split('dist/|d|=')[1].split()[0]), float(s.split('pred=')[1].split()[0])
        assert abs(ratio - pred) < 1e-3 * pred, s
    assert_lines(red_team2['R6'], b_stored('== R6'))


@pytest.mark.slow
def test_r7_product_needs_covering_segment(red_team2):
    """S6-a: the B second layer reproduces f g exactly if its segment covers the image, not if clipped."""
    cover, clip = red_team2['R7']
    assert float(cover.split('=')[-1]) < 1e-35 and float(clip.split('=')[-1]) > 0.1
    assert_lines(red_team2['R7'], b_stored('== R7'), floor=1e-35)
