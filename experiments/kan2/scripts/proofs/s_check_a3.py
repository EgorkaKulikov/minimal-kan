"""S-a, часть 3: (i) порядок 1 у TE в S3-a -- от коллокации или от пространства; (ii) S2-a скан. Draft."""
import sys, math, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[4] / 'src')); sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import torch
from kan2.basis import MinimalSplineBasis as MSB
from kan2.families import TExp, ExpTrig, ExpPair
from kan2.grids import uniform
from kan2.lsq import Reflected, solve_linear_ode, evaluate, fit_edge
pi = math.pi


def u2(t, e):
    A, B = e / (1 + (e * pi) ** 2), 1 / (pi * (1 + (e * pi) ** 2))
    C2 = (2 * A - 1) / (1 - np.exp(-1 / e)); C1 = -(1 - A) - C2
    return t + A * np.cos(pi * t) + B * np.sin(pi * t) + C1 + C2 * np.exp((t - 1) / e)


F = {'f=cos+1': (lambda t: torch.cos(pi * t) + 1, u2)}
ts = np.linspace(0, 1, 4001)
print('== S3-a(ii) f=cos+1, TE: best LSQ relL2 | colloc interior-only x_k+th*h (th=0.4/0.6); n=8..64')
for e in (1e-1, 1e-2, 1e-4):
    for lab in ('best', 'col.4', 'col.6', 'col2pt'):
        row = []
        for n in (8, 16, 32, 64):
            bl = Reflected(MSB(uniform(n), TExp(1 / e), check=False), 0, 1); x = uniform(n).numpy(); h = 1 / n
            if lab == 'best':
                c, _ = fit_edge(bl, ts, u2(ts, e))
            else:
                col = (np.concatenate([x[:-1] + 0.25 * h, x[:-1] + 0.75 * h]) if lab == 'col2pt'
                       else x[:-1] + (0.4 if lab == 'col.4' else 0.6) * h)
                c = solve_linear_ode(bl, lambda t: (0.0, 1.0, -e), F['f=cos+1'][0], col,
                                     [(0.0, 0, 0.0), (1.0, 0, 0.0)])['coeffs']
            d = evaluate(bl, c, ts) - u2(ts, e); row.append(np.linalg.norm(d) / np.linalg.norm(u2(ts, e)))
        print(f"eps={e:g} {lab}: " + ' '.join(f'{v:.2e}' for v in row) + '  ord ' +
              ','.join(f'{math.log2(row[i] / row[i + 1]):.2f}' for i in range(3)))
print('== S2-a scan: relL2 dist(f, S_theta), n=16 uniform')
f = 1 + ts + np.exp(-5 * ts)
print('TE, f in V_TE(5): ' + ' '.join(f'{l}:{fit_edge(MSB(uniform(16), TExp(l), check=False), ts, f)[1] / np.linalg.norm(f):.1e}'
                                    for l in (1, 3, 4.5, 5, 5.5, 8, 20)))
f = 1 + np.exp(-ts) * (np.cos(6 * ts) + np.sin(6 * ts))
print('ET, f in V_ET(1,6): ' + ' '.join(f'({a},{b}):{fit_edge(MSB(uniform(16), ExpTrig(a, b), check=False), ts, f)[1] / np.linalg.norm(f):.1e}'
                                      for a, b in ((1, 6), (0, 6), (1, 5), (2, 6), (1, 12))))
f = 1 + np.exp(-2 * ts) + 3 * np.exp(-7 * ts)
print('EP, f in V_EP(2,7): ' + ' '.join(f'({p},{q}):{fit_edge(MSB(uniform(16), ExpPair(p, q), check=False), ts, f)[1] / np.linalg.norm(f):.1e}'
                                      for p, q in ((2, 7), (1, 7), (2, 6), (2, 14), (3, 7))))
for n in (2, 4):
    print(f'TE n={n}: ' + ' '.join(f'{l}:{fit_edge(MSB(uniform(n), TExp(l), check=False), ts, 1 + ts + np.exp(-5 * ts))[1]:.1e}' for l in (3, 5, 8)))
