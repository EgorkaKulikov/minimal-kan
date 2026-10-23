# -*- coding: utf-8 -*-
"""(N) = (N1): w_k = omega_{k-1}(x_k) != 0 for E_{p,q}, tE_lam, ET_{a,b} (role 03, draft).
Run from project root: python3 experiments/scripts/kan2/proofs/q1a_n_new.py
-> experiments/raw/kan2/proofs/q1a_n_new.txt
A (sympy): D(a,u)=det(phi(a),phi'(a),phi(a+u)); D(a,0)=0, dD/du=g(a+u),
   g(s)=rho'(a)sigma'(s)-sigma'(a)rho'(s); g(s)|_{a=0}=W(0)*K(s), K(0)=0, K'(0)=1;
   closed forms D0(u)=D(0,u); ET: I(m pi/b); limits p->q, lam->0, alpha->0, u->0.
B (kan2 + independent numpy): w_k from library vs w_k=beta_k/(alpha_k+beta_k) (Q1-a step 4(a)),
   beta_k=-D(h_{k-1})/D'(h_{k-1}), alpha_k=D(-h_k)/D'(-h_k), D'(v)=det(phi0,phi0',phi'(v)).
   Random nonuniform grids, step ratio = 1e3, 20 grids per parameter set."""
import sys, math
from pathlib import Path
R = Path(__file__).resolve().parents[4]   # repository root
sys.path.insert(0, str(R / 'src'))
import numpy as np
import sympy as sp
OUT = open(R / 'experiments/raw/kan2/proofs/q1a_n_new.txt', 'w')


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s); OUT.write(s + '\n'); OUT.flush()


# ---------------- A: symbolic ----------------
t, s, a = sp.symbols('t s a', real=True)
u, p, q, lam, be = sp.symbols('u p q lambda beta', positive=True)
al = sp.symbols('alpha', nonnegative=True)
FS = {'E': ((sp.exp(-p*t), sp.exp(-q*t)), (sp.exp(-p*s) - sp.exp(-q*s))/(q - p)),
      'tE': ((t, sp.exp(-lam*t)), (1 - sp.exp(-lam*s))/lam),
      'ET': ((sp.exp(-al*t)*sp.cos(be*t), sp.exp(-al*t)*sp.sin(be*t)), sp.exp(-al*s)*sp.sin(be*s)/be)}
rng0 = np.random.default_rng(0)
D0s = {}
log('# A. symbolic: D(a,u)=det(phi(a),phi\'(a),phi(a+u)), K = normalized kernel')
for nm, ((rho, sig), K) in FS.items():
    phi = sp.Matrix([1, rho, sig]); d1 = phi.diff(t)
    D = sp.Matrix.hstack(phi.subs(t, a), d1.subs(t, a), phi.subs(t, a + u)).det()
    g = rho.diff(t).subs(t, a)*sig.diff(t).subs(t, s) - sig.diff(t).subs(t, a)*rho.diff(t).subs(t, s)
    W = sp.simplify(sp.Matrix.hstack(phi, d1, d1.diff(t)).det())
    W0 = W.subs(t, 0)
    e1 = sp.simplify(D.subs(u, 0))
    r2 = D.diff(u) - g.subs(s, a + u)
    e2 = sp.simplify(sp.expand(sp.expand_trig(sp.expand(r2))))
    num = 0.0
    for _ in range(5):
        sub = {a: rng0.uniform(-2, 2), u: rng0.uniform(.1, 3), p: .7, q: 2.3, lam: 1.9, al: .6, be: 2.2}
        num = max(num, abs(float(r2.subs(sub).evalf(30))))
    e3 = sp.simplify(g.subs(a, 0) - W0*K)
    D0 = sp.simplify(D.subs(a, 0)); D0s[nm] = (D0, W0)
    IK = sp.simplify(sp.integrate(K, (s, 0, u)))
    e4 = sp.simplify(D0 - W0*IK)
    log(f'{nm}: W(t)={W}; D(a,0)={e1}; dD/du-g(a+u): sym={e2}, num30={num:.1e}; g|a=0 - W0*K = {e3}')
    log(f'   D0(u)={D0};  int_0^u K = {IK};  D0-W0*intK = {e4}')
log('ET: I(u)=int_0^u e^{-as}sin(bs)ds; I(m pi/b) =',
    sp.simplify(sp.integrate(sp.exp(-al*s)*sp.sin(be*s), (s, 0, u)).subs(u, sp.Symbol('m')*sp.pi/be)))
log('limit p->q of D0_E/(q-p):', sp.simplify(sp.limit(D0s['E'][0]/(q - p), q, p)))
log('limit lam->0 of D0_tE/W0:', sp.limit(sp.simplify(D0s['tE'][0]/D0s['tE'][1]), lam, 0))
log('alpha=0 of D0_ET/W0:', sp.simplify((D0s['ET'][0]/D0s['ET'][1]).subs(al, 0).rewrite(sp.cos)))
for nm, (D0, W0) in D0s.items():
    log(f'u->0 series D0_{nm}/W0:', sp.series(sp.simplify(D0/W0), u, 0, 4).removeO())

# ---------------- B: numeric ----------------
import torch
from kan2.basis import MinimalSplineBasis
from kan2.families import ExpPair, TExp, ExpTrig
DT = torch.float64


def phis(nm, P, v):
    """phi(v), phi'(v), both times the common factor e^{-c}, c=max(0,-mu*v) (mu = max decay rate);
    a common factor does not change ratios of det(phi0, phi0', .)."""
    v = np.atleast_1d(np.asarray(v, float)); mu = {'E': P[-1], 'tE': P[0], 'ET': P[0]}[nm]
    c = np.maximum(0.0, -mu*v); o, z = np.exp(-c), np.zeros_like(v)
    if nm == 'E':
        p_, q_ = P; ep, eq = np.exp(-p_*v - c), np.exp(-q_*v - c)
        return np.stack([o, ep, eq], -1), np.stack([z, -p_*ep, -q_*eq], -1)
    if nm == 'tE':
        l_, = P; e = np.exp(-l_*v - c)
        return np.stack([o, v*o, e], -1), np.stack([z, o, -l_*e], -1)
    a_, b_ = P; e = np.exp(-a_*v - c); cc, sn = e*np.cos(b_*v), e*np.sin(b_*v)
    return np.stack([o, cc, sn], -1), np.stack([z, -a_*cc - b_*sn, -a_*sn + b_*cc], -1)


def w_formula(nm, P, xe):
    f0, d0 = phis(nm, P, 0.0)
    det = lambda x: np.linalg.det(np.stack(np.broadcast_arrays(f0, d0, x), -1))
    hl, hr = np.diff(xe)[:-1], np.diff(xe)[1:]
    fl, dl = phis(nm, P, hl); fr, dr = phis(nm, P, -hr)
    bk = -det(fl)/det(dl); ak = det(fr)/det(dr)
    return bk/(ak + bk), np.abs(det(fl)/phis_W0(nm, P))


def phis_W0(nm, P):
    return {'E': lambda: -P[0]*P[1]*(P[1]-P[0]), 'tE': lambda: P[0]**2,
            'ET': lambda: P[1]*(P[0]**2 + P[1]**2)}[nm]()


MK = {'E': lambda P: ExpPair(*P), 'tE': lambda P: TExp(*P), 'ET': lambda P: ExpTrig(*P)}


def run(nm, P, x, check=True):
    b = MinimalSplineBasis(torch.tensor(x, dtype=DT), MK[nm](P), check=check)
    n = len(x) - 1; X = torch.tensor(x, dtype=DT)
    E = b.eval(X); k = torch.arange(n + 1)
    w = E[k, k + 1].numpy()
    tt = torch.linspace(x[0], x[-1], 1501, dtype=DT)
    pou = (b.eval(tt).sum(1) - 1).abs().max().item()
    wf, dn = w_formula(nm, P, b.x_ext.numpy())
    return w, wf, dn, pou, b


def grid(rng, L=1.0):
    n = int(rng.integers(8, 25)); h = np.exp(rng.uniform(0, math.log(1e3), n))
    i, j = rng.choice(n, 2, replace=False); h[i], h[j] = 1.0, 1e3
    x = np.concatenate([[0.], np.cumsum(h)]); return x/x[-1]*L


PS = {'E': [(1., 2.), (2., 7.), (10., 20.), (50., 100.)], 'tE': [(1.,), (10.,), (100.,), (1000.,)],
      'ET': [(0.1, 1.), (1., 4.), (3., 12.), (0., 4.)]}
log('\n# B. w_k=om_{k-1}(x_k), k=0..n; 20 random grids/param set, step ratio 1e3; '
    'dw=max|w_lib-w_formula|; Dn=min|D0(h)/W0| over steps')
rng = np.random.default_rng(2026)
for nm, plist in PS.items():
    for P in plist:
        for cmode in ((None,) if nm != 'ET' else ('mid', 'edge')):
            mw, dw, mdn, mp, nfail, cmax = 1e9, 0., 1e9, 0., 0, 0.
            for g in range(20):
                x = grid(rng)
                if nm == 'ET':
                    c = rng.uniform(.3, .99) if cmode == 'mid' else (0.999, 0.9999)[g % 2]
                    x = x*c*math.pi/(P[1]*np.diff(x).max()); cmax = max(cmax, c)
                try:
                    w, wf, dn, pou, _ = run(nm, P, x)
                except Exception as ex:
                    nfail += 1; last = repr(ex)[:80]; continue
                mw = min(mw, np.abs(w).min()); mp = max(mp, pou)
                with np.errstate(all='ignore'):
                    dd = np.abs(w - wf); dw = max(dw, np.nanmax(dd) if np.isfinite(dd).any() else np.nan)
                    mdn = min(mdn, np.nanmin(dn))
            tag = f'{nm}{P}' + (f' {cmode} max(beta*maxh/pi)={cmax}' if nm == 'ET' else '')
            log(f'{tag}: min|w|={mw:.3e} dw={dw:.1e} minDn={mdn:.2e} maxPoU={mp:.1e} fail={nfail}'
                + (f' ({last})' if nfail else ''))

log('\n# red-team')
rng = np.random.default_rng(7)
for nm, P in [('E', (1., 1.01)), ('E', (1., 1.001)), ('tE', (1e-2,)), ('tE', (1e-3,))]:
    try:
        x = grid(rng); w, wf, dn, pou, _ = run(nm, P, x, check=False)
        log(f'{nm}{P}: min|w|={np.abs(w).min():.3e} dw={np.nanmax(np.abs(w-wf)):.1e} PoU={pou:.1e}')
    except Exception as ex:
        log(f'{nm}{P}: FAIL {repr(ex)[:100]}')
for al_ in (0.0, 0.5):
    x = np.linspace(0, 8*1.5*math.pi, 9)
    try:
        w, wf, dn, pou, _ = run('ET', (al_, 1.), x, check=False)
        log(f'ET({al_},1) uniform beta*h=1.5pi, 9 nodes: min|w|={np.abs(w).min():.3e} '
            f'dw={np.nanmax(np.abs(w-wf)):.1e} PoU={pou:.1e}')
    except Exception as ex:
        log(f'ET({al_},1) beta*h=1.5pi: FAIL {repr(ex)[:100]}')
OUT.close()
