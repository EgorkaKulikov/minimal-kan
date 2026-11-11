"""Nondegeneracy of the local systems of the projection-type operator ("theta"): thm:Q-class(v) and
rem:Q-classic (new-kan2 sec6-qi-theory.tex). Former qi_proj_nondeg.py {sym,uni,num} and
qi_proj_nondeg_r1.py.

sym (sympy): for quadratic B-splines det Omega_j (5x5 interior) and det hatOmega_k (3x3 edge) equal the
  closed forms of rem:Q-classic on any grid; all polynomial coefficients are positive.
uni: library B vs explicit B-splines; T/ET sweep of beta h / pi across 1 (sign change of det at 1);
  tE with lambda h up to 50.
num (slow): min|det|, max cond on Shishkin / geometric grids and 30 random grids (neighbour ratio up to
  6e3); det > 0 on every grid.
r1: Wronskians of the families (sympy), zero of W for H_{p,q} with |p| > |q|, T_gamma = ET(0, gamma)
  gives identical omega, sign of det M_j along random grids.
Stored output: data/qi_proj_nondeg.txt, data/qi_proj_nondeg_r1.txt.
"""
import math

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
import torch
from _stored import assert_lines, stored_lines

from minimal_kan.basis import ExpPair, ExpTrig, Hyp, MinimalSplineBasis as MSB, Poly, TExp, Trig, grid as grids
from minimal_kan.fit.qi import make_qi

DT = torch.float64


def bq(kn, t, pc):  # quadratic B-spline on knots kn, piece pc
    t0, t1, t2, t3 = kn
    if pc == 0:
        return (t - t0) ** 2 / ((t2 - t0) * (t1 - t0))
    if pc == 1:
        return (t - t0) * (t2 - t) / ((t2 - t0) * (t2 - t1)) + (t3 - t) * (t - t1) / ((t3 - t1) * (t2 - t1))
    return (t3 - t) ** 2 / ((t3 - t1) * (t3 - t2))


def nondeg_stored(part):
    return [s for s in stored_lines('qi_proj_nondeg.txt', f'## part {part}', '## part') if not s.startswith('[time]')]


# ------------------------------------------------------------------ sym
@pytest.fixture(scope='module')
def sym():
    s = sp.symbols('s0:7', positive=True)          # s_k = h_{j-2+k}
    X = [sp.Integer(0)]
    for v in s:
        X.append(X[-1] + v)                         # X[k] = x_{j-2+k}

    def val(r, p, c):
        pc = c - r
        return sp.Integer(0) if (pc < 0 or pc > 2) else bq(X[r:r + 4], p, pc)
    pts = [(X[2], 2), ((X[2] + X[3]) / 2, 2), ((X[3] + X[4]) / 2, 3), ((X[4] + X[5]) / 2, 4), (X[5], 4)]
    rows, Ls = [], []
    for r in range(5):
        ent = [sp.cancel(sp.together(val(r, *pts[k]))) for k in range(5)]
        L = sp.Integer(1)
        for e in ent:
            L = sp.lcm(L, sp.fraction(e)[1])
        Ls.append(sp.factor(L))
        rows.append([sp.expand(sp.cancel(e * L)) for e in ent])
    d = sp.expand(sp.Matrix(rows).det(method='berkowitz'))
    M3 = sp.Matrix(3, 3, lambda r, k: sp.cancel(val(r, [X[2], (X[2] + X[3]) / 2, X[3]][k], 2)))
    return dict(s=s, rows=rows, Ls=Ls, d=d, det=d / sp.prod(Ls), det3=sp.factor(sp.cancel(M3.det())))


def test_bspline_local_determinants_closed_form(sym):
    s, d = sym['s'], sym['d']
    pattern = [[int(e != 0) for e in row] for row in sym['rows']]
    assert pattern == [[1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [0, 1, 1, 1, 0], [0, 0, 1, 1, 1], [0, 0, 0, 1, 1]]
    cf = sp.Poly(d, *s).coeffs()
    assert len(cf) == 36 and all(c > 0 for c in cf) and (min(cf), max(cf)) == (256, 1120)
    hm, h0, hp = s[2], s[3], s[4]   # h_j, h_{j+1}, h_{j+2}
    manuscript = (hm * hp * (9 * (hm + h0) * (h0 + hp) - hm * hp)
                  / (32 * (s[1] + s[2]) * (s[2] + s[3]) * (s[3] + s[4]) * (s[4] + s[5])))
    assert sp.simplify(sym['det'] - manuscript) == 0                    # rem:Q-classic, det Omega_j
    assert sp.simplify(sym['det3'] - s[2] ** 2 / (2 * (s[1] + s[2]) * (s[2] + s[3]))) == 0  # det hatOmega_k
    assert sp.nsimplify(sym['det'].subs({v: 1 for v in s})) == sp.Rational(35, 512)


def test_bspline_local_determinant_values(sym):
    s = sym['s']
    f = sp.lambdify(s, sym['det'], 'numpy')
    rng = np.random.default_rng(1)
    Z = 10.0 ** rng.uniform(-4, 4, (20000, 7))
    dv = f(*Z.T)
    got = [f'[sym] 20000 log-uniform step sets in [1e-4,1e4]^5: det5 min={dv.min():.3e} max={dv.max():.3e} '
           f'(all>0: {bool((dv > 0).all())})']
    for k in range(1, 6):
        for e in (1e-4, 1e4):
            av = [1.0] * 7
            av[k] = e
            got.append(f'[sym] det5(s{k}={e:g}, others 1) = {f(*av):.3e}')
    ref = [r for r in nondeg_stored('sym') if r.startswith(('[sym] 20000', '[sym] det5('))]
    assert_lines(got, ref, floor=0.0)


# ------------------------------------------------------------------ library systems
def systems(basis):
    x, n = basis.x, basis.n
    xb = 0.5 * (x[:-1] + x[1:])
    tau = torch.cat([torch.stack([x[:-1], xb], 1).reshape(-1), x[-1:]])
    A = basis.eval(tau).detach().numpy()
    ints = [A[np.ix_([2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 5, 2 * j + 6], [i + 2 for i in range(j - 2, j + 3)])].T
            for j in range(0, n - 2)]
    E = [([0, 1, 2], [-2, -1, 0]), ([2, 3, 4], [-1, 0, 1]), ([2 * n - 2, 2 * n - 1, 2 * n], [n - 3, n - 2, n - 1]),
         ([2 * n - 4, 2 * n - 3, 2 * n - 2], [n - 4, n - 3, n - 2])]
    edges = [A[np.ix_(S, [i + 2 for i in R])].T for S, R in E]
    return ints, edges, A, tau.numpy()


def swept(gen, x):  # max over cells of the angle swept by (rho', sigma') / pi
    mx = 0.0
    for k in range(len(x) - 1):
        d = gen.phi(torch.linspace(float(x[k]), float(x[k + 1]), 401, dtype=DT), 1).detach().numpy()
        if d.shape[-1] != 3:
            d = d.T
        a = np.unwrap(np.arctan2(d[:, 2], d[:, 1]))
        mx = max(mx, abs(a[-1] - a[0]))
    return mx / math.pi


def test_uniform_sweeps_and_bspline_check():
    """part uni: library B = explicit B-splines; det of the local systems changes sign exactly when
    beta h crosses pi (the step bound of thm:Q-class(v) for T/ET); tE stays nondegenerate at lambda h = 50."""
    got = []
    h = 10.0 ** np.random.default_rng(0).uniform(-2, 2, 10)
    xn = np.concatenate([[0.0], np.cumsum(h)])
    xn /= xn[-1]
    b = MSB(torch.tensor(xn), Poly(), check=False)
    _, _, A, tau = systems(b)
    n = len(xn) - 1
    h0, h1 = xn[1] - xn[0], xn[-1] - xn[-2]
    xe = np.concatenate([[xn[0] - 2 * h0, xn[0] - h0], xn, [xn[-1] + h1, xn[-1] + 2 * h1]])
    V = np.zeros_like(A)
    for i in range(-2, n):
        kn = list(xe[i + 2:i + 6])
        for m, t in enumerate(tau):
            for pc in range(3):
                if kn[pc] <= t <= kn[pc + 1]:
                    V[m, i + 2] = bq(kn, t, pc)
                    break
    assert np.abs(A - V).max() < 1e-14
    got.append(f'[check] library omega^B vs explicit quadratic B-splines (random grid 0): max|diff| = {np.abs(A - V).max():.2e}')
    xu = grids.uniform(10)
    for fam in ('T', 'ET'):
        for kap in (0.5, 0.9, 0.99, 0.999, 1.0, 1.01, 1.2, 1.5, 1.9):
            g = Trig(kap * math.pi / 0.1) if fam == 'T' else ExpTrig(1., kap * math.pi / 0.1)
            ints, edges, A, tau = systems(MSB(xu, g, check=False))
            di = [np.linalg.det(m) for m in ints]
            de = [np.linalg.det(m) for m in edges]
            if kap < 1:
                assert min(di) > 0
            elif kap == 1.01:
                assert max(di) < 0
            got.append(f'[uni {fam}] bh/pi={kap:5.3f} det_int in [{min(di):+.3e},{max(di):+.3e}] '
                       f'cond_int={max(np.linalg.cond(m) for m in ints):.2e} '
                       f'min|det_edge|={min(abs(np.array(de))):.2e} max|A|={np.abs(A).max():.2e} '
                       f'finite={bool(np.isfinite(A).all())}')
    for lh in (1., 10., 50.):
        ints, edges, A, tau = systems(MSB(xu, TExp(lh / 0.1), check=False))
        got.append(f'[uni tE] lh={lh:g} min|det_int|={min(abs(np.linalg.det(m)) for m in ints):.3e} '
                   f'cond_int={max(np.linalg.cond(m) for m in ints):.2e} '
                   f'min|det_edge|={min(abs(np.linalg.det(m)) for m in edges):.2e}')
    ref = nondeg_stored('uni')
    # bh/pi = 1 is exactly degenerate: det ~ 1e-16 and cond ~ 1e16..1e17 are rounding; skip those lines
    deg = [i for i, r in enumerate(ref) if 'bh/pi=1.000' in r]
    assert len(deg) == 2
    for i in deg:
        assert 'cond_int=' in got[i] and float(got[i].split('cond_int=')[1].split()[0]) > 1e15
    keep = [i for i in range(len(ref)) if i not in deg]
    assert_lines([got[i] for i in keep], [ref[i] for i in keep], floor=1e-300)


def fams(hmax):
    return [('B', lambda: Poly()), ('H(1,2)', lambda: Hyp(1., 2.)), ('E(1,3)', lambda: ExpPair(1., 3.)),
            ('E(20,60)', lambda: ExpPair(20., 60.)), ('tE(1)', lambda: TExp(1.)), ('tE(lh=50)', lambda: TExp(50. / hmax)),
            ('T(gh=.9pi)', lambda: Trig(0.9 * math.pi / hmax)), ('ET(1,bh=.9pi)', lambda: ExpTrig(1., 0.9 * math.pi / hmax)),
            ('ET(1,bh=.999pi)', lambda: ExpTrig(1., 0.999 * math.pi / hmax))]


def run_num(tag, gl):
    agg, out = {}, []
    for x in gl:
        hmax = float((x[1:] - x[:-1]).max())
        for name, mk in fams(hmax):
            a = agg.setdefault(name, dict(di=1e300, ci=0., de=1e300, ce=0., sw=0., ok=0, tot=0, pos=0, tm=set(), err=''))
            try:
                g = mk()
                b = MSB(x, g, check=False)
                ints, edges, A, tau = systems(b)
                dets = [np.linalg.det(m) for m in ints]
                a['di'] = min(a['di'], min(abs(v) for v in dets))
                a['pos'] += int(all(v > 0 for v in dets))
                a['ci'] = max(a['ci'], max(np.linalg.cond(m) for m in ints))
                a['de'] = min(a['de'], min(abs(np.linalg.det(m)) for m in edges))
                a['ce'] = max(a['ce'], max(np.linalg.cond(m) for m in edges))
                a['sw'] = max(a['sw'], swept(g, x.numpy()))
                a['tot'] += 1
                op = make_qi('theta', b, strict=False)
                a['ok'] += int(bool(op.ok))
                a['tm'].add(tuple(op.templates[-1][0]))
            except Exception as ex:  # noqa: BLE001 -- recorded in the report line, as in the former script
                a['err'] = type(ex).__name__ + ':' + str(ex)[:70]
    for name, a in agg.items():
        out.append(f"[{tag}] {name:15s} min|det_int|={a['di']:.2e} max cond_int={a['ci']:.2e} det_int>0 on {a['pos']}/{a['tot']} grids; "
                   f"min|det_edge|={a['de']:.2e} max cond_edge={a['ce']:.2e}; swept/pi<={a['sw']:.3f}; qi ok {a['ok']}/{a['tot']}; "
                   f"tmpl(j=-1) {sorted(a['tm'])} {a['err']}")
    return agg, out


@pytest.mark.slow
@pytest.mark.filterwarnings('ignore:QI .theta.:RuntimeWarning')  # E(20,60): built with strict=False on purpose
def test_local_systems_nondegenerate_on_rough_grids():
    """part num: det of every interior local system > 0 on all special and random grids (thm:Q-class(v));
    the theta operator is built on all of them except E(20,60) on the two strongest Shishkin grids, where
    the edge system for j=-2 underflows in float64 (recorded in the stored output)."""
    got = []
    SG = [grids.shishkin_right(16, 1e-4), grids.shishkin_both(16, 1e-6), grids.geometric(10, 1 / 3.), grids.geometric(8, 0.1)]
    for x in SG:
        hh = x[1:] - x[:-1]
        got.append(f'[grid] special n={len(hh)} hmax/hmin={float(hh.max() / hh.min()):.2e} '
                   f'max nb ratio={float(torch.maximum(hh[1:] / hh[:-1], hh[:-1] / hh[1:]).max()):.2e}')
    agg, lines = run_num('shish/geom', SG)
    got += lines
    assert all(a['pos'] == a['tot'] == 4 for a in agg.values())
    RG = []
    for sd in range(30):
        h = 10.0 ** np.random.default_rng(sd).uniform(-2, 2, 10)
        x = np.concatenate([[0.0], np.cumsum(h)])
        RG.append(torch.tensor(x / x[-1]))
    rat = max(float(np.max(np.maximum(np.diff(x.numpy())[1:] / np.diff(x.numpy())[:-1],
                                      np.diff(x.numpy())[:-1] / np.diff(x.numpy())[1:]))) for x in RG)
    got.append(f'[grid] 30 random grids n=10, steps 10^U(-2,2), max neighbour ratio = {rat:.2e}')
    agg, lines = run_num('random', RG)
    got += lines
    assert all(a['pos'] == a['tot'] == a['ok'] == 30 for a in agg.values())
    assert_lines(got, nondeg_stored('num'), floor=1e-300)


# ------------------------------------------------------------------ r1
def test_wronskians_of_families():
    t, p, q, lam, al, be, g = sp.symbols('t p q lambda alpha beta gamma', real=True)
    F = {'B': ((t, t ** 2), 2), 'E': ((sp.exp(-p * t), sp.exp(-q * t)), p * q * (p - q) * sp.exp(-p * t) * sp.exp(-q * t)),
         'tE': ((t, sp.exp(-lam * t)), lam ** 2 * sp.exp(-lam * t)),
         'ET': ((sp.exp(-al * t) * sp.cos(be * t), sp.exp(-al * t) * sp.sin(be * t)), be * (al ** 2 + be ** 2) * sp.exp(-2 * al * t)),
         'T': ((sp.sin(g * t), sp.cos(g * t)), -g ** 3),
         'H': ((sp.sinh(p * t), sp.cosh(q * t)), p * q * (q * sp.cosh(p * t) * sp.cosh(q * t) - p * sp.sinh(p * t) * sp.sinh(q * t)))}
    for k, ((r, s), W_exp) in F.items():
        W = sp.diff(r, t) * sp.diff(s, t, 2) - sp.diff(s, t) * sp.diff(r, t, 2)
        assert sp.simplify(W - W_exp) == 0, k


@pytest.mark.parametrize('pv,qv,zeros', [(2, 1, ['0.65847895']), (3, 1, ['0.41572147']), (1, 2, []), (1, 1, []),
                                         (-2, 1, ['0.65847895'])])
def test_h_wronskian_zero_iff_p_gt_q(pv, qv, zeros):
    """W of H_{p,q} vanishes at tanh(pt) tanh(qt) = q/p, i.e. only for |p| > |q| (stored zeros)."""
    f = lambda x: mp.tanh(pv * x) * mp.tanh(qv * x) - mp.mpf(qv) / pv  # noqa: E731
    xs = [mp.mpf(i) / 50 for i in range(1, 500)]
    roots = [mp.findroot(f, (u, u + mp.mpf(1) / 50), solver='anderson') for u in xs if f(u) * f(u + mp.mpf(1) / 50) < 0]
    assert [mp.nstr(r_, 8) for r_ in roots] == zeros


def test_bspline_d_vectors():
    t, x0, x1, x2 = sp.symbols('t x0 x1 x2', real=True)
    phi = lambda x: sp.Matrix([1, x, x ** 2])  # noqa: E731
    dphi = lambda x: sp.Matrix([0, 1, 2 * x])  # noqa: E731
    dB = lambda x: sp.Matrix([x ** 2, -2 * x, 1])  # noqa: E731
    assert list(phi(t).cross(dphi(t))) == [t ** 2, -2 * t, 1]
    assert sp.expand(dB(x0).cross(dB(x1))[0] - 2 * (x1 - x0)) == 0
    G = sp.Matrix.hstack(dB(x0), dB(x1), dB(x2)).T.det()
    assert sp.expand(G + 2 * (x0 - x1) * (x0 - x2) * (x1 - x2)) == 0


def r1_grid(sd):
    h = 10.0 ** np.random.default_rng(sd).uniform(-2, 2, 10)
    x = np.concatenate([[0.0], np.cumsum(h)])
    return torch.tensor(x / x[-1])


def tau_of(x):
    xb = 0.5 * (x[:-1] + x[1:])
    return torch.cat([torch.stack([x[:-1], xb], 1).reshape(-1), x[-1:]])


def test_trig_equals_exptrig_alpha_zero():
    """T_gamma = P ET(0, gamma) with first row of P = (1,0,0): identical omega (thm:S-exist remark)."""
    mx = 0.0
    tt = torch.linspace(0, 1, 2001, dtype=DT)
    for sd in range(10):
        x = r1_grid(sd)
        gm = 0.97 * math.pi / float((x[1:] - x[:-1]).max())
        A1 = MSB(x, Trig(gm), check=False).eval(tt).detach().numpy()
        A2 = MSB(x, ExpTrig(0.0, gm), check=False).eval(tt).detach().numpy()
        mx = max(mx, np.abs(A1 - A2).max())
    assert mx < 1e-14   # stored 9.99e-16


def r1_dets(b):
    x, n = b.x, b.n
    A = b.eval(tau_of(x)).detach().numpy()
    di = [np.linalg.det(A[np.ix_([2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 5, 2 * j + 6], range(j, j + 5))].T) for j in range(0, n - 2)]
    de = [np.linalg.det(A[np.ix_([2 * k, 2 * k + 1, 2 * k + 2], range(k, k + 3))].T) for k in range(0, n)]
    return di, de


def test_determinant_sign_on_random_grids():
    """Sign part of thm:Q-class(v): det M_j > 0 and det hatM_k > 0 on 30 random grids (ratio up to 6e3).
    E(-2,5) (p < 0) is rejected by the library (ExpPair requires 0 < p < q) and is not checked here;
    the stored output records the same rejection."""
    got = []
    for name, mk in (('B', lambda hm: Poly()), ('E(1,3)', lambda hm: ExpPair(1., 3.)), ('tE(30)', lambda hm: TExp(30.)),
                     ('ET(.5,.99pi/h)', lambda hm: ExpTrig(.5, .99 * math.pi / hm)), ('T(.99pi/h)', lambda hm: Trig(.99 * math.pi / hm))):
        pos5 = pos3 = tot = 0
        m5 = m3 = 1e300
        for sd in range(30):
            x = r1_grid(sd)
            di, de = r1_dets(MSB(x, mk(float((x[1:] - x[:-1]).max())), check=False))
            tot += 1
            pos5 += int(min(di) > 0)
            pos3 += int(min(de) > 0)
            m5, m3 = min(m5, min(di)), min(m3, min(de))
        assert pos5 == pos3 == tot == 30, name
        got.append(f'[sign] {name:15s}: all det M_j>0 on {pos5}/{tot} grids (min {m5:.2e}); '
                   f'all det hatM_k>0 (k=0..n-1) on {pos3}/{tot} (min {m3:.2e})')
    with pytest.raises(ValueError, match='0 < p < q'):
        ExpPair(-2., 5.)
    ref = [r for r in stored_lines('qi_proj_nondeg_r1.txt') if r.startswith('[sign]') and 'E(-2,5)' not in r]
    assert_lines(got, ref, floor=1e-300)
