"""S-a, часть 2 (kan2, float64): S3-a/b/c, S4-a, S6-a. Статус draft. Запуск из корня репозитория."""
import sys, math, numpy as np, torch
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[4] / 'src'))
from kan2.basis import MinimalSplineBasis as MSB
from kan2.families import TExp, Hyp, ExpTrig
from kan2.generating import Poly, Trig
from kan2.grids import uniform, shishkin_right
from kan2.lsq import Reflected, solve_linear_ode, evaluate, fit_edge, design
pi, NS, EPS = math.pi, [8, 16, 32, 64], [1e-1, 1e-2, 1e-3, 1e-4]
T = lambda a: torch.tensor(np.asarray(a, float), dtype=torch.float64)


def u1(t, e): return t - (np.exp((t - 1) / e) - np.exp(-1 / e)) / (1 - np.exp(-1 / e))


def u2(t, e):
    A, B = e / (1 + (e * pi) ** 2), 1 / (pi * (1 + (e * pi) ** 2))
    C2 = (2 * A - 1) / (1 - np.exp(-1 / e)); C1 = -(1 - A) - C2
    return t + A * np.cos(pi * t) + B * np.sin(pi * t) + C1 + C2 * np.exp((t - 1) / e)


F = {'f=1': (lambda t: torch.ones_like(t), u1), 'f=cos+1': (lambda t: torch.cos(pi * t) + 1, u2)}


def method(name, n, e):
    if name.startswith('TE'):
        x = uniform(n).numpy(); h = 1 / n
        bl = Reflected(MSB(uniform(n), TExp(1 / e), check=False), 0, 1)
        th = 0.6 if name == 'TE.4s' else 0.4
        return bl, np.concatenate([x, x[:-1] + th * h])
    x = (uniform(n) if name == 'B.uni' else shishkin_right(n, e)).numpy()
    return MSB(T(x), Poly(), check=False), (x[:-1] + x[1:]) / 2


print('== S3-a  -eps u\'\'+u\'=f, u(0)=u(1)=0; cells: relL2 / max|err| out [0,1-6eps] / in layer; n=8,16,32,64')
for fn, (ff, ue) in F.items():
    for m in ('TE.4s', 'TE.4t', 'B.uni', 'B.shk'):
        for e in EPS:
            ts = np.unique(np.concatenate([np.linspace(0, 1, 4001), 1 - 6 * e * np.linspace(0, 1, 2001)]))
            ts = ts[ts >= 0]; lay = ts >= 1 - 6 * e; row, eo = [], []
            for n in NS:
                bl, col = method(m, n, e)
                r = solve_linear_ode(bl, lambda t: (0.0, 1.0, -e), ff, col, [(0.0, 0, 0.0), (1.0, 0, 0.0)])
                d = evaluate(bl, r['coeffs'], ts) - ue(ts, e)
                eo.append(np.abs(d[~lay]).max())
                row.append(f"{np.linalg.norm(d) / np.linalg.norm(ue(ts, e)):.1e}/{eo[-1]:.1e}/{np.abs(d[lay]).max():.1e}")
            od = [math.log2(eo[i] / eo[i + 1]) if eo[i + 1] > 0 else 0 for i in range(3)]
            print(f"{fn} {m} eps={e:g}: " + ' '.join(row) + "  ord_out=" + ','.join(f'{o:.2f}' for o in od))


class Sh:
    def __init__(s, b, c): s.b, s.c = b, c
    n_basis = property(lambda s: s.b.n_basis)
    def eval(s, t, deriv=0): return s.b.eval(torch.as_tensor(t) - s.c, deriv)


print('== S3-b  -eps^2 u\'\'+u=1, H(1/eps,1/eps) in t-1/2, n=16, colloc nodes+mid: max|err|')
ts = np.linspace(0, 1, 2001)
for e in (1e-1, 1e-2, 3e-3):
    bl = Sh(MSB(uniform(16, -0.5, 0.5), Hyp(1 / e, 1 / e), check=False), 0.5)
    x = uniform(16).numpy(); col = np.concatenate([x, (x[:-1] + x[1:]) / 2])
    r = solve_linear_ode(bl, lambda t: (1.0, 0.0, -e * e), lambda t: torch.ones_like(t), col, [(0.0, 0, 0.0), (1.0, 0, 0.0)])
    s = np.abs(ts - 0.5) / e
    ue = 1 - np.exp(s - 0.5 / e) * (1 + np.exp(-2 * s)) / (1 + np.exp(-1 / e))
    print(f"eps={e:g}: {np.abs(evaluate(bl, r['coeffs'], ts) - ue).max():.2e} cond={r['cond']:.1e}")

print('== S3-c  u\'\'+2a u\'+(a^2+b^2)u=a^2+b^2, ET(1,6), n=16, u(0)=u(1)=0: max|err|')
a, b = 1.0, 6.0; c2 = (math.cos(b) - math.exp(a)) / math.sin(b)
bl = MSB(uniform(16), ExpTrig(a, b), check=False); x = uniform(16).numpy()
r = solve_linear_ode(bl, lambda t: (a * a + b * b, 2 * a, 1.0), lambda t: torch.full_like(t, a * a + b * b),
                     np.concatenate([x, x[:-1] + 0.4 / 16]), [(0.0, 0, 0.0), (1.0, 0, 0.0)])
ue = 1 + np.exp(-a * ts) * (-np.cos(b * ts) + c2 * np.sin(b * ts))
print(f"{np.abs(evaluate(bl, r['coeffs'], ts) - ue).max():.2e}")

print('== S4-a  relL2 dist(f, S_theta(1+delta)), n=16 uniform, LSQ on 2001 pts')
cases = {'TE lam*=5': (lambda d: TExp(5 * (1 + d)), 1 + ts + np.exp(-5 * ts)),
         'ET alpha*=1 (beta=6)': (lambda d: ExpTrig(1 + d, 6.0), 1 + np.exp(-ts) * (np.cos(6 * ts) + np.sin(6 * ts))),
         'ET beta*=6 (alpha=1)': (lambda d: ExpTrig(1.0, 6 * (1 + d)), 1 + np.exp(-ts) * (np.cos(6 * ts) + np.sin(6 * ts)))}
for k, (g, f) in cases.items():
    es = [fit_edge(MSB(uniform(16), g(d), check=False), ts, f)[1] / np.linalg.norm(f) for d in (1e-1, 1e-2, 1e-3, 1e-4, 0.0)]
    print(f"{k}: " + ' '.join(f'{v:.2e}' for v in es) + '  slopes ' + ','.join(f'{math.log10(es[i] / es[i + 1]):.2f}' for i in range(3)))

print('== S6-a  [2,2R,1]: exact first layer (LSQ in V_phi, n=8), second layer B (n=4) by direct LSQ')


def edge(gen, fx, refl=False):
    bb = MSB(uniform(8), gen, check=False); bb = Reflected(bb, 0, 1) if refl else bb
    xs = np.linspace(0, 1, 801); c, _ = fit_edge(bb, xs, fx(xs)); return lambda s: evaluate(bb, c, s)


g1 = np.linspace(0, 1, 41); X, Y = [v.ravel() for v in np.meshgrid(g1, g1)]; ep, k, w = 0.02, 2.0, 2 * pi
tg = {'T1 e^{-4y}sin2x': ([(edge(Trig(2.0), lambda s: np.sin(2 * s)), edge(TExp(4.0), lambda s: np.exp(-4 * s)))],),
      'T2 sin(pi x)sin(pi y)': ([(edge(Trig(pi), lambda s: np.sin(pi * s)), edge(Trig(pi), lambda s: np.sin(pi * s)))],),
      'T3 e^{-(1-x)/0.02}sin(pi y)': ([(edge(TExp(1 / ep), lambda s: np.exp(-(1 - s) / ep), True), edge(Trig(pi), lambda s: np.sin(pi * s)))],),
      'T4 e^{-kx}cos(wy-kx), R=2': ([(edge(ExpTrig(k, k), lambda s: np.exp(-k * s) * np.cos(k * s)), edge(Trig(w), lambda s: np.cos(w * s))),
                                     (edge(ExpTrig(k, k), lambda s: np.exp(-k * s) * np.sin(k * s)), edge(Trig(w), lambda s: np.sin(w * s)))],)}
ex = {'T1 e^{-4y}sin2x': np.exp(-4 * Y) * np.sin(2 * X), 'T2 sin(pi x)sin(pi y)': np.sin(pi * X) * np.sin(pi * Y),
      'T3 e^{-(1-x)/0.02}sin(pi y)': np.exp(-(1 - X) / ep) * np.sin(pi * Y),
      'T4 e^{-kx}cos(wy-kx), R=2': np.exp(-k * X) * np.cos(w * Y - k * X)}
for name, (pairs,) in tg.items():
    cols = []
    for fx, gy in pairs:
        for sg in (1, -1):
            hv = fx(X) + sg * gy(Y); lo, hi = hv.min() - 0.1, hv.max() + 0.1
            cols.append(design(MSB(uniform(4, lo, hi), Poly(), check=False), hv))
    A = np.hstack(cols); c, *_ = np.linalg.lstsq(A, ex[name], rcond=None)
    print(f"{name}: width={2 * len(pairs)} max|err|/max|f| = {np.abs(A @ c - ex[name]).max() / np.abs(ex[name]).max():.2e}")
