"""Red-team S3-c(i), S4-a, S6-a (роль 03, draft). Вывод дописывается в experiments/raw/kan2/proofs/s_check_b.txt"""
import sys, random, numpy as np, mpmath as mp
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from s_core import MPSpline, mpfam, mpnodes, dot
from s_check_b import row, rgrid
mp.mp.dps = 40; random.seed(11); E = mp.exp; S, Ch = mp.sinh, mp.cosh


def mat(sp, ts, vf): return np.array([[float(v) for v in row(sp, mp.mpf(t), vf)] for t in ts])


print('== R5 S3-c(i): -eps^2u\"+u=1, u(0)=u(1)=0, H(1/eps) in t-1/2, uniform n=8')
for eps in [0.1, 0.02]:
    k = mp.mpf(1)/eps; ph = lambda t: (1, S(k*(t-.5)), Ch(k*(t-.5))); dph = lambda t: (0, k*Ch(k*(t-.5)), k*S(k*(t-.5)))
    d2 = lambda t: (0, k*k*S(k*(t-.5)), k*k*Ch(k*(t-.5))); x = [i/8 for i in range(9)]; sp = MPSpline(ph, dph, mpnodes(x))
    ts = sorted(x+[(x[i]+x[i+1])/2 for i in range(8)]); us = lambda t: 1-np.cosh((t-.5)/eps)/np.cosh(.5/eps)
    L = -eps**2*mat(sp, ts, d2)+mat(sp, ts, ph); B = mat(sp, [0, 1], ph); tt = np.linspace(0, 1, 201); V = mat(sp, tt, ph)
    for name, idx in [('full', range(len(ts))), ('3 rows', [3, 8, 13])]:
        A = np.vstack([L[list(idx)], B]); b = np.r_[np.ones(len(idx)), 0, 0]; c = np.linalg.lstsq(A, b, rcond=None)[0]
        print('eps=%g %-6s rank=%d/%d resid=%.1e err=%.1e' % (eps, name, np.linalg.matrix_rank(A), A.shape[1], np.linalg.norm(A@c-b), abs(V@c-us(tt)).max()))
print('== R6 S4-a: TE lam*=5, f=0.5+t-exp(-5t); dist on 401 pts (discrete L2, rel)')
tt = np.linspace(0, 1, 401); f = 0.5+tt-np.exp(-5*tt); df = tt*np.exp(-5*tt)


def dist(lam, n, g):
    phi, dphi = mpfam('TE', lam=lam); sp = MPSpline(phi, dphi, mpnodes([i/n for i in range(n+1)])); V = mat(sp, tt, phi)
    return np.linalg.norm(V@np.linalg.lstsq(V, g, rcond=None)[0]-g)/np.linalg.norm(f)
for n in [4, 8, 16]:
    pred = 5*dist(5, n, df)
    for dl in [1e-2, 1e-3, 1e-4]:
        D = dist(5*(1+dl), n, f); print('n=%2d delta=%.0e dist=%.3e dist/|d|=%.4e pred=%.4e upper=%.4e' % (n, dl, D, D/dl, pred, 5*np.linalg.norm(df)/np.linalg.norm(f)))
print('== R7 S6-a: R=1, f=EP(1,3) combo on [0,1], g=ET(.5,2) combo on [0,1]; second layer B on image')
fx = MPSpline(*mpfam('EP', p=1, q=3), mpnodes(rgrid(6, -1, 0))); gy = MPSpline(*mpfam('ET', al=.5, be=2), mpnodes(sorted([0]+[random.random() for _ in range(5)]+[1.0])))
af = (mp.mpf(.2), mp.mpf(1), mp.mpf(-.5)); ag = (mp.mpf(-.1), mp.mpf(.7), mp.mpf(.4))
cf = [dot(af, fx.a(j)) for j in range(-2, fx.n)]; cg = [dot(ag, gy.a(j)) for j in range(-2, gy.n)]
X1 = float(fx.X[fx.n+2]); ev = lambda sp, c, t, ph: sum(u*v for u, v in zip(row(sp, t, ph), c))
pf, pg = mpfam('EP', p=1, q=3)[0], mpfam('ET', al=.5, be=2)[0]; pts = [(mp.mpf(random.random()*X1), mp.mpf(random.random())) for _ in range(30)]
Z = [ev(fx, cf, x, pf)+s*ev(gy, cg, y, pg) for x, y in pts for s in (1, -1)]; lo, hi = min(Z), max(Z)
for name, (a, b) in [('cover', (lo-.1, hi+.1)), ('clip', (lo/2, hi/2))]:
    zb = MPSpline(*mpfam('B'), mpnodes(sorted([float(a), float(b)]+[float(a+(b-a)*random.random()) for _ in range(3)]))); cb = [dot((0, 0, mp.mpf(1)/4), zb.a(j)) for j in range(-2, zb.n)]
    sq = lambda z: ev(zb, cb, min(max(z, zb.X[2]), zb.X[zb.n+2]), mpfam('B')[0])
    err = max(abs(sq(ev(fx, cf, x, pf)+ev(gy, cg, y, pg))-sq(ev(fx, cf, x, pf)-ev(gy, cg, y, pg))-dot(af, pf(x))*dot(ag, pg(y))) for x, y in pts)
    print('%-5s segment=[%.2f,%.2f] image=[%.2f,%.2f] max|net-fg|=%.1e' % (name, float(a), float(b), float(lo), float(hi), float(err)))
