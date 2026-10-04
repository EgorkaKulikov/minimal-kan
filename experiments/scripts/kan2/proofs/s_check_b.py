"""Red-team S1-S6 (роль 03, draft). Эталон s_core (mpmath). Вывод: experiments/raw/kan2/proofs/s_check_b.txt"""
import sys, random, numpy as np, mpmath as mp
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from s_core import MPSpline, mpfam, mpnodes, dot, cross, det3
mp.mp.dps = 60; random.seed(7); E = mp.exp; f2 = lambda v: float(v)


def rgrid(n, lo, hi):
    x = [0.0]
    for _ in range(n): x.append(x[-1]+10**random.uniform(lo, hi))
    return x


def G(sp, i): return det3(sp.d(i-1), sp.d(i), sp.d(i+1))
def Dl(sp, i): return cross(sp.d(i), sp.d(i+1))[0]


def loc(sp, k, v):
    d, a = sp.d, sp.a
    wk = dot(d(k), v)/dot(d(k), a(k))
    wk1 = dot(d(k-1), v)/dot(d(k-1), a(k-1))-dot(d(k-1), a(k))/dot(d(k-1), a(k-1))*wk
    return (dot(d(k+1), v)/dot(d(k+1), a(k-2)), wk1, wk)


def row(sp, t, vf):
    x = sp.X[2:sp.n+3]; k = max(0, min(sp.n-1, max(i for i in range(sp.n+1) if x[i] <= t)))
    r = [mp.mpf(0)]*(sp.n+2); w = loc(sp, k, vf(t))
    for m in range(3): r[k-2+m+2] = w[m]
    return r


def chain(fam, par, grids):
    phi, dphi = mpfam(fam, **par); bad = 0; idm = 0
    for x in grids:
        sp = MPSpline(phi, dphi, mpnodes(x)); n = sp.n
        Gs = [G(sp, i) for i in range(n+1)]; Ds = [Dl(sp, i) for i in range(-1, n+1)]
        if 0 in Gs+Ds or len({mp.sign(g) for g in Gs}) > 1 or len({mp.sign(g) for g in Ds}) > 1: bad += 1
        for k in range(n):
            l = sp.link(k); idm = max(idm, abs(l-Gs[k]*Gs[k+1]/(Ds[k]*Ds[k+1]*Ds[k+2]))/abs(l))
    return bad, f2(idm)


print('== R1 S1-a EP/TE: 150 grids n=6, steps 1e-3..maxstep, dps=450 (global coords); bad=sign/zero of Delta,G; id=link-GG/DDD')
mp.mp.dps = 450
for fam, par, hi in [('EP', dict(p=1, q=2.5), 1.48), ('EP', dict(p=0.2, q=7), 1.0), ('TE', dict(lam=1), 1.48), ('TE', dict(lam=20), 0.5)]:
    gr = [rgrid(6, -3, hi) for _ in range(150)]
    try: print(fam, par, 'maxstep=%.1f' % 10**hi, 'bad=%d id=%.1e' % chain(fam, par, gr))
    except ZeroDivisionError: print(fam, par, 'ZeroDivision (underflow at dps)')
mp.mp.dps = 60
print('== R2 ET: uniform beta*h=1.5pi (beta=1): min|link|, any zero')
for al in [0, 0.5]:
    phi, dphi = mpfam('ET', al=al, be=1); sp = MPSpline(phi, dphi, mpnodes([1.5*mp.pi*i for i in range(7)]))
    L = [abs(sp.link(k)) for k in range(sp.n)]; print('alpha=%g min|link|=%.3e' % (al, f2(min(L))), 'G-signs', {int(mp.sign(G(sp, i))) for i in range(sp.n+1)})
for al in [0, 0.5, 2]:
    gr = []
    for _ in range(150):
        x = rgrid(6, -3, 0); s = 0.999*f2(mp.pi)/max(x[i+1]-x[i] for i in range(6)); gr.append([v*s for v in x])
    print('ET alpha=%g beta*maxh<pi, ratio<=1e3:' % al, 'bad=%d id=%.1e' % chain('ET', dict(al=al, be=1), gr))
print('== R3 S2-a: sigma_min/sigma_max of [1,rho_th,sigma_th,f] on 12 pts of [0.3,0.6]')
def smin(ph, f):
    M = mp.matrix([[1, ph(t)[1], ph(t)[2], f(t)] for t in mp.linspace(0.3, 0.6, 12)])
    for j in range(4):
        c = mp.norm(M[:, j]); M[:, j] = M[:, j]/c
    s = mp.svd_r(M, compute_uv=False); return f2(min(s)/max(s))
C = [('EP*', 'EP', dict(p=1, q=2.5), lambda t: .3+.7*E(-t)-.4*E(-2.5*t)), ('EP swap', 'EP', dict(p=2.5, q=1), None),
     ('EP p=1.1', 'EP', dict(p=1.1, q=2.5), None), ('EP c1=0,p=1.7', 'EP', dict(p=1.7, q=2.5), lambda t: .3-.4*E(-2.5*t)),
     ('TE*', 'TE', dict(lam=3), lambda t: 1+2*t-E(-3*t)), ('TE lam=3.3', 'TE', dict(lam=3.3), None),
     ('TE c2=0,lam=7', 'TE', dict(lam=7), lambda t: 1+2*t), ('ET*', 'ET', dict(al=.5, be=6), lambda t: 1+E(-.5*t)*(mp.cos(6*t)+.3*mp.sin(6*t))),
     ('ET be=-6', 'ET', dict(al=.5, be=-6), None), ('ET be=6.3', 'ET', dict(al=.5, be=6.3), None), ('ET al=.6', 'ET', dict(al=.6, be=6), None)]
for name, fam, par, f in C:
    fc = f or fc; print('%-14s %.2e' % (name, smin(mpfam(fam, **par)[0], fc)))
print('== R4 S2-b: c_j=alpha.a_j; max|sum c w - alpha.phi| on 40 pts; alpha from c; cond(A)')
al3 = (mp.mpf('0.3'), mp.mpf(-1.2), mp.mpf('0.8'))
for fam, par in [('EP', dict(p=1, q=3)), ('TE', dict(lam=4)), ('ET', dict(al=1, be=1))]:
    phi, dphi = mpfam(fam, **par); sp = MPSpline(phi, dphi, mpnodes(rgrid(7, -1, 0.45)))
    c = [dot(al3, sp.a(j)) for j in range(-2, sp.n)]; xs = sp.X[2:sp.n+3]
    e = max(abs(sum(u*v for u, v in zip(row(sp, t, phi), c))-dot(al3, phi(t))) for t in [xs[0]+random.random()*(xs[-1]-xs[0]) for _ in range(40)])
    A = mp.matrix([list(sp.a(j)) for j in range(-2, sp.n)]); ar = mp.qr_solve(A, mp.matrix(c))[0]
    print(fam, 'repr=%.1e alpha_err=%.1e cond=%.1e' % (f2(e), f2(max(abs(ar[i]-al3[i]) for i in range(3))), np.linalg.cond(np.array(A.tolist(), float))))
