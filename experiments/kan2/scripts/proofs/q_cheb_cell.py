# -*- coding: utf-8 -*-
"""Q-cheb-cell: чебышёвость V_phi=span{1,rho,sigma} на ячейке [a,a+h].
Тесты: (R) случайные c, знакоперемены + касания на сетке; (A) u=det[phi(t1),phi(t2),phi(t)]
и u=det[phi(t0),phi'(t0),phi(t)]: частное u/((t-t1)(t-t2)), u/(t-t0)^2 постоянного знака
<=> нет третьего нуля (с кратностью). Вывод: experiments/raw/kan2/proofs/q_cheb_cell.txt"""
import os
import numpy as np

rng = np.random.default_rng(20261004)
N = 2001


def fam(name, par):
    e = np.exp
    if name == 'B':
        f = lambda t: [t, t**2]; d = lambda t: [1 + 0*t, 2*t]
    elif name == 'E':
        p, q = par; f = lambda t: [e(-p*t), e(-q*t)]; d = lambda t: [-p*e(-p*t), -q*e(-q*t)]
    elif name == 'tE':
        l, = par; f = lambda t: [t, e(-l*t)]; d = lambda t: [1 + 0*t, -l*e(-l*t)]
    elif name == 'H':
        p, q = par; f = lambda t: [np.sinh(p*t), np.cosh(q*t)]; d = lambda t: [p*np.cosh(p*t), q*np.sinh(q*t)]
    elif name == 'ET':
        a, b = par; c, s = np.cos, np.sin
        f = lambda t: [e(-a*t)*c(b*t), e(-a*t)*s(b*t)]
        d = lambda t: [e(-a*t)*(-a*c(b*t) - b*s(b*t)), e(-a*t)*(-a*s(b*t) + b*c(b*t))]
    else:  # 'T'
        g, = par; f = lambda t: [np.sin(g*t), np.cos(g*t)]; d = lambda t: [g*np.cos(g*t), -g*np.sin(g*t)]
    P = lambda t: np.array([np.ones_like(t)] + f(t))
    D = lambda t: np.array([np.zeros_like(t)] + d(t))
    return P, D


def col(F, x):
    return F(np.array([x]))[:, 0]


def check(P, D, a, h, nc=50, nadv=50):
    t = np.linspace(a, a + h, N); Ph = P(t)
    C = rng.standard_normal((nc, 3)) / np.abs(Ph).max(axis=1)
    U = C @ Ph
    s = (np.diff(np.sign(U), axis=1) != 0).sum(1)
    A = np.abs(U)
    m = (A[:, 1:-1] < A[:, :-2]) & (A[:, 1:-1] < A[:, 2:]) & (A[:, 1:-1] < 1e-9*A.max(1, keepdims=True))
    zmax = int((s + 2*m.sum(1)).max())
    worst = np.inf
    for i in range(nadv):
        if i % 3 == 0:  # двукратный нуль в t0
            t0 = a + h*rng.random(); c = np.cross(col(P, t0), col(D, t0))
            den = (t - t0)**2; mask = np.abs(t - t0) > 1e-3*h
        else:
            t1, t2 = np.sort(a + h*rng.random(2)); c = np.cross(col(P, t1), col(P, t2))
            den = (t - t1)*(t - t2); mask = (np.abs(t - t1) > 1e-3*h) & (np.abs(t - t2) > 1e-3*h)
        q = (c @ Ph)[mask]/den[mask]
        r = q.min()/q.max() if q.max() > 0 else q.max()/q.min()
        worst = min(worst, r)
    return zmax, worst


def rnz(lo, hi):
    return rng.choice([-1, 1])*rng.uniform(lo, hi)


def sample(name):
    a0 = rng.uniform(-2, 2)
    if name == 'B':
        return (), a0, rng.uniform(.05, 6)
    if name == 'E':
        while True:
            p, q = rnz(.2, 3), rnz(.2, 3)
            if abs(p - q) > .2:
                return (p, q), a0, rng.uniform(.05, 3)
    if name == 'tE':
        return (rnz(.2, 3),), a0, rng.uniform(.05, 4)
    if name == 'H':  # 0<|p|<=|q|
        p, q = sorted([rng.uniform(.2, 3), rng.uniform(.2, 3)])
        return (p*rng.choice([-1, 1]), q*rng.choice([-1, 1])), a0, rng.uniform(.05, 3)
    if name == 'ET':
        b = rnz(.3, 3); return (rng.uniform(-1, 1), b), a0, rng.uniform(.02, .999)*np.pi/abs(b)
    g = rnz(.3, 3); return (g,), a0, rng.uniform(.02, .999)*np.pi/abs(g)


def scan(name, par, a, h, K=3000):
    P, _ = fam(name, par); t = np.linspace(a, a + h, N); Ph = P(t)
    for _ in range(K):
        t1, t2 = np.sort(a + h*rng.random(2))
        u = np.cross(col(P, t1), col(P, t2)) @ Ph
        ch = np.diff(np.sign(u)) != 0
        if ch.sum() >= 3:
            return int(ch.sum()), (round(t1, 4), round(t2, 4)), np.round(t[:-1][ch], 4).tolist()
    return 0, None, None


out = ['# Q-cheb-cell: 200 ячеек x (50 случайных c + 50 адверсариальных u) на семейство, N=%d' % N]
for name in ['B', 'E', 'tE', 'H', 'ET', 'T']:
    Z, Wst = 0, np.inf
    for _ in range(200):
        par, a, h = sample(name); z, w = check(*fam(name, par), a, h)
        Z, Wst = max(Z, z), min(Wst, w)
    out.append('%-3s max_zeros(R)=%d  min_ratio(A)=%.3e  (>0: нет третьего нуля)' % (name, Z, Wst))
out.append('# за порогом (поиск 3 знакоперемен у u=det[phi(t1),phi(t2),phi(t)])')
for name, par, a, k in [('ET', (.5, 1.), 0., 1.05), ('ET', (.5, 1.), 0., 1.2), ('ET', (.5, 1.), 0., 1.5),
                        ('ET', (.5, 1.), 0., 1.9), ('ET', (2., 1.), 0., 1.2), ('T', (1.,), 0., 1.5),
                        ('T', (1.,), 0., 1.95), ('T', (1.,), 0., 2.05)]:
    s, tt, zz = scan(name, par, a, k*np.pi/abs(par[-1]))
    out.append('%s%s beta*h=%.2f*pi: sign_changes=%d tau=%s zeros=%s' % (name, par, k, s, tt, zz))
for par, a, h in [((2., 1.), .3, .7), ((2., 1.), 1., 2.)]:
    s, tt, zz = scan('H', par, a, h)
    z, w = check(*fam('H', par), a, h)
    out.append('H%s cell[%.1f,%.1f] (t*=0.65848): sign_changes=%d tau=%s zeros=%s min_ratio=%.3e'
               % (par, a, a + h, s, tt, zz, w))
txt = '\n'.join(out); print(txt)
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'raw', 'kan2', 'proofs', 'q_cheb_cell.txt')
open(p, 'w', encoding='utf-8').write(txt + '\n')
