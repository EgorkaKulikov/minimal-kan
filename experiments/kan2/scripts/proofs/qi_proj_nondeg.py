# -*- coding: utf-8 -*-
"""Nondegeneracy of theta (projection-type QI) local systems on arbitrary grids. Draft, role 03.
part sym: det M_j for quadratic B-splines (5x5 interior, 3x3 one-cell edge) via row-scaled polynomial matrix.
part num: library min|det|, max cond on special (Shishkin, geometric) and 30 random grids (nb ratio <= 1e4).
part uni: library B vs explicit B-splines; T/ET sweep of beta*h/pi across 1; tE with lambda*h up to 50.
Each part <= 55 s (signal.alarm). Usage: python qi_proj_nondeg.py {sym|num|uni}; out experiments/raw/kan2/proofs/qi_proj_nondeg.<part>.part"""
import sys, os, math, time, warnings, signal
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4))  # repository root
import numpy as np
warnings.simplefilter("ignore")
T0 = time.time(); OUT = []; BUDGET = 46.0
class Stop(BaseException): pass
def P(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); OUT.append(s)
def bq(kn, t, pc):   # quadratic B-spline on knots kn, piece pc
    t0, t1, t2, t3 = kn
    if pc == 0: return (t-t0)**2/((t2-t0)*(t1-t0))
    if pc == 1: return (t-t0)*(t2-t)/((t2-t0)*(t2-t1)) + (t3-t)*(t-t1)/((t3-t1)*(t2-t1))
    return (t3-t)**2/((t3-t1)*(t3-t2))

def part_sym():
    import sympy as sp
    s = sp.symbols('s0:7', positive=True)          # s_k = h_{j-2+k}
    X = [sp.Integer(0)]
    for v in s: X.append(X[-1]+v)                  # X[k] = x_{j-2+k}
    def val(r, p, c):
        pc = c - r
        return sp.Integer(0) if (pc < 0 or pc > 2) else bq(X[r:r+4], p, pc)
    pts = [(X[2], 2), ((X[2]+X[3])/2, 2), ((X[3]+X[4])/2, 3), ((X[4]+X[5])/2, 4), (X[5], 4)]
    rows, Ls = [], []
    for r in range(5):
        ent = [sp.cancel(sp.together(val(r, *pts[k]))) for k in range(5)]
        L = sp.Integer(1)
        for e in ent: L = sp.lcm(L, sp.fraction(e)[1])
        Ls.append(sp.factor(L)); rows.append([sp.expand(sp.cancel(e*L)) for e in ent])
    P("[sym] pattern M_j (B):", [[int(e != 0) for e in row] for row in rows])
    P("[sym] row scalings L_r:", Ls)
    d = sp.expand(sp.Matrix(rows).det(method='berkowitz'))
    pol = sp.Poly(d, *s); cf = pol.coeffs()
    P(f"[sym] det(diag(L)M_j): vars {sorted(str(v) for v in d.free_symbols)}, terms {len(cf)}, all coeffs>0: {all(c > 0 for c in cf)}, coeff range [{min(cf)},{max(cf)}] ({time.time()-T0:.1f}s)")
    if len(cf) < 40: P("[sym] det(diag(L)M_j) =", sp.factor(d))
    det = d/sp.prod(Ls)
    P("[sym] det5 uniform =", sp.nsimplify(det.subs({v: 1 for v in s})))
    f = sp.lambdify(s, det, "numpy")
    rng = np.random.default_rng(1); Z = 10.0**rng.uniform(-4, 4, (20000, 7))
    dv = f(*Z.T); P(f"[sym] 20000 log-uniform step sets in [1e-4,1e4]^5: det5 min={dv.min():.3e} max={dv.max():.3e} (all>0: {bool((dv > 0).all())})")
    for k in range(1, 6):
        for e in (1e-4, 1e4):
            av = [1.0]*7; av[k] = e
            P(f"[sym] det5(s{k}={e:g}, others 1) = {f(*av):.3e}")
    M3 = sp.Matrix(3, 3, lambda r, k: sp.cancel(val(r, [X[2], (X[2]+X[3])/2, X[3]][k], 2)))
    P("[sym] det3 (cell [x0,x1], rows -2,-1,0, B) =", sp.factor(sp.cancel(M3.det())))

def lib():
    import torch
    torch.set_default_dtype(torch.float64)
    from minimal_kan.kan2.basis import MinimalSplineBasis
    from minimal_kan.kan2.generating import Poly, Trig
    from minimal_kan.kan2.families import Hyp, ExpPair, TExp, ExpTrig
    from minimal_kan.kan2 import grids
    from minimal_kan.kan2.qi import make_qi
    return torch, MinimalSplineBasis, Poly, Trig, Hyp, ExpPair, TExp, ExpTrig, grids, make_qi

def systems(torch, basis):
    x, n = basis.x, basis.n
    xb = 0.5*(x[:-1]+x[1:])
    tau = torch.cat([torch.stack([x[:-1], xb], 1).reshape(-1), x[-1:]])
    A = basis.eval(tau).detach().numpy()
    ints = [A[np.ix_([2*j, 2*j+1, 2*j+3, 2*j+5, 2*j+6], [i+2 for i in range(j-2, j+3)])].T for j in range(0, n-2)]
    E = [([0, 1, 2], [-2, -1, 0]), ([2, 3, 4], [-1, 0, 1]), ([2*n-2, 2*n-1, 2*n], [n-3, n-2, n-1]), ([2*n-4, 2*n-3, 2*n-2], [n-4, n-3, n-2])]
    edges = [A[np.ix_(S, [i+2 for i in R])].T for S, R in E]
    return ints, edges, A, tau.numpy()

def swept(torch, gen, x):   # max over cells of angle swept by (rho', sigma') / pi
    mx = 0.0
    for k in range(len(x)-1):
        d = gen.phi(torch.linspace(float(x[k]), float(x[k+1]), 401), 1).detach().numpy()
        if d.shape[-1] != 3: d = d.T
        a = np.unwrap(np.arctan2(d[:, 2], d[:, 1])); mx = max(mx, abs(a[-1]-a[0]))
    return mx/math.pi

def part_num():
    torch, MSB, Poly, Trig, Hyp, ExpPair, TExp, ExpTrig, grids, make_qi = lib()
    def fams(hmax):
        return [("B", lambda: Poly()), ("H(1,2)", lambda: Hyp(1., 2.)), ("E(1,3)", lambda: ExpPair(1., 3.)),
                ("E(20,60)", lambda: ExpPair(20., 60.)), ("tE(1)", lambda: TExp(1.)), ("tE(lh=50)", lambda: TExp(50./hmax)),
                ("T(gh=.9pi)", lambda: Trig(0.9*math.pi/hmax)), ("ET(1,bh=.9pi)", lambda: ExpTrig(1., 0.9*math.pi/hmax)),
                ("ET(1,bh=.999pi)", lambda: ExpTrig(1., 0.999*math.pi/hmax))]
    def run(tag, gl):
        agg = {}; done = 0
        for x in gl:
            if time.time()-T0 > BUDGET: P(f"[{tag}] TRUNCATED after {done} grids"); break
            hmax = float((x[1:]-x[:-1]).max())
            for name, mk in fams(hmax):
                a = agg.setdefault(name, dict(di=1e300, ci=0., de=1e300, ce=0., sw=0., ok=0, tot=0, pos=0, tm=set(), err=""))
                try:
                    g = mk(); b = MSB(x, g, check=False); ints, edges, A, tau = systems(torch, b)
                    dets = [np.linalg.det(m) for m in ints]
                    a["di"] = min(a["di"], min(abs(v) for v in dets)); a["pos"] += int(all(v > 0 for v in dets))
                    a["ci"] = max(a["ci"], max(np.linalg.cond(m) for m in ints))
                    a["de"] = min(a["de"], min(abs(np.linalg.det(m)) for m in edges))
                    a["ce"] = max(a["ce"], max(np.linalg.cond(m) for m in edges))
                    a["sw"] = max(a["sw"], swept(torch, g, x.numpy())); a["tot"] += 1
                    op = make_qi("theta", b, strict=False); a["ok"] += int(bool(op.ok)); a["tm"].add(tuple(op.templates[-1][0]))
                except Exception as ex:
                    a["err"] = type(ex).__name__ + ":" + str(ex)[:70]
            done += 1
        for name, a in agg.items():
            P(f"[{tag}] {name:15s} min|det_int|={a['di']:.2e} max cond_int={a['ci']:.2e} det_int>0 on {a['pos']}/{a['tot']} grids; "
              f"min|det_edge|={a['de']:.2e} max cond_edge={a['ce']:.2e}; swept/pi<={a['sw']:.3f}; qi ok {a['ok']}/{a['tot']}; tmpl(j=-1) {sorted(a['tm'])} {a['err']}")
    SG = [grids.shishkin_right(16, 1e-4), grids.shishkin_both(16, 1e-6), grids.geometric(10, 1/3.), grids.geometric(8, 0.1)]
    for x in SG:
        hh = x[1:]-x[:-1]; P(f"[grid] special n={len(hh)} hmax/hmin={float(hh.max()/hh.min()):.2e} max nb ratio={float(torch.maximum(hh[1:]/hh[:-1], hh[:-1]/hh[1:]).max()):.2e}")
    run("shish/geom", SG)
    RG = []
    for sd in range(30):
        h = 10.0**np.random.default_rng(sd).uniform(-2, 2, 10); x = np.concatenate([[0.0], np.cumsum(h)]); RG.append(torch.tensor(x/x[-1]))
    rat = max(float(np.max(np.maximum(np.diff(x.numpy())[1:]/np.diff(x.numpy())[:-1], np.diff(x.numpy())[:-1]/np.diff(x.numpy())[1:]))) for x in RG)
    P(f"[grid] 30 random grids n=10, steps 10^U(-2,2), max neighbour ratio = {rat:.2e}")
    run("random", RG)

def part_uni():
    torch, MSB, Poly, Trig, Hyp, ExpPair, TExp, ExpTrig, grids, make_qi = lib()
    h = 10.0**np.random.default_rng(0).uniform(-2, 2, 10); xn = np.concatenate([[0.0], np.cumsum(h)]); xn /= xn[-1]
    b = MSB(torch.tensor(xn), Poly(), check=False); _, _, A, tau = systems(torch, b)
    n = len(xn)-1; h0, h1 = xn[1]-xn[0], xn[-1]-xn[-2]
    xe = np.concatenate([[xn[0]-2*h0, xn[0]-h0], xn, [xn[-1]+h1, xn[-1]+2*h1]]); V = np.zeros_like(A)
    for i in range(-2, n):
        kn = list(xe[i+2:i+6])
        for m, t in enumerate(tau):
            for pc in range(3):
                if kn[pc] <= t <= kn[pc+1]: V[m, i+2] = bq(kn, t, pc); break
    P(f"[check] library omega^B vs explicit quadratic B-splines (random grid 0): max|diff| = {np.abs(A-V).max():.2e}")
    xu = grids.uniform(10)
    for fam in ("T", "ET"):
        for kap in (0.5, 0.9, 0.99, 0.999, 1.0, 1.01, 1.2, 1.5, 1.9):
            try:
                g = Trig(kap*math.pi/0.1) if fam == "T" else ExpTrig(1., kap*math.pi/0.1)
                b = MSB(xu, g, check=False); ints, edges, A, tau = systems(torch, b)
                di = [np.linalg.det(m) for m in ints]; de = [np.linalg.det(m) for m in edges]
                P(f"[uni {fam}] bh/pi={kap:5.3f} det_int in [{min(di):+.3e},{max(di):+.3e}] cond_int={max(np.linalg.cond(m) for m in ints):.2e} "
                  f"min|det_edge|={min(abs(np.array(de))):.2e} max|A|={np.abs(A).max():.2e} finite={bool(np.isfinite(A).all())}")
            except Exception as ex:
                P(f"[uni {fam}] bh/pi={kap} FAIL {type(ex).__name__}: {str(ex)[:80]}")
    for lh in (1., 10., 50.):
        b = MSB(xu, TExp(lh/0.1), check=False); ints, edges, A, tau = systems(torch, b)
        P(f"[uni tE] lh={lh:g} min|det_int|={min(abs(np.linalg.det(m)) for m in ints):.3e} cond_int={max(np.linalg.cond(m) for m in ints):.2e} min|det_edge|={min(abs(np.linalg.det(m)) for m in edges):.2e}")

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "sym"
    def _al(sig, fr): raise Stop()
    signal.signal(signal.SIGALRM, _al); signal.alarm(55)
    try: {"sym": part_sym, "num": part_num, "uni": part_uni}[part]()
    except Stop: P(f"[{part}] STOPPED by 55 s alarm")
    P(f"[time] part {part}: {time.time()-T0:.1f}s")
    open(os.path.join(ROOT, "experiments", "raw", "kan2", "proofs", f"qi_proj_nondeg.{part}.part"), "w", encoding="utf-8").write(f"## part {part}\n" + "\n".join(OUT) + "\n")
