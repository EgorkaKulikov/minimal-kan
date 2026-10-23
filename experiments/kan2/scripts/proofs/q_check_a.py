#!/usr/bin/env python3
"""Q-a quick checks (roles 01/02, status draft). Run from project root:
python3 experiments/kan2/scripts/proofs/q_check_a.py -> experiments/kan2/raw/proofs/q_check_a.txt.
Part 1 (here): stencil widths, decay, ||Lambda||_inf, Schoenberg defect.
Part 2 (q_check_a_part2.py): nodes rank, GD/Adam, min-norm, penalty."""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[4]   # repository root
import torch
from minimal_kan.kan2 import grids
from minimal_kan.kan2.basis import MinimalSplineBasis
from minimal_kan.kan2.families import Hyp
from minimal_kan.kan2.generating import Poly, Trig
from minimal_kan.kan2.qi import make_qi, KINDS
DT = torch.float64
OUT = open(R / 'experiments/kan2/raw/proofs/q_check_a.txt', 'w')


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s); OUT.write(s + '\n'); OUT.flush()


FAM = {'B': Poly, 'T2': lambda: Trig(2.0), 'H22': lambda: Hyp(2.0, 2.0)}
NS = (10, 20, 40)


def grid(g, n):
    return grids.uniform(n) if g == 'u' else grids.random_perturbed(n, seed=3)


def basis(f, g, n):
    return MinimalSplineBasis(grid(g, n), FAM[f]())


def width(L, rel=1e-14):
    return int((L.abs() > rel * L.abs().max()).sum(1).max())


def phi(b, t):
    P = b.gen.phi(t)
    return P if (P.shape[-1] == 3 and P.shape[0] == t.numel()) else P.T


log('# q_check_a part 1; grids: u = uniform, r = random_perturbed(seed=3, mu=2)')
log('## 1 interp (Lambda=A^{-1}): max nonzeros per row (|.|>1e-14 max) / N')
for f in FAM:
    for g in 'ur':
        log(f, g, *[f'n={n}:{width(make_qi("interp", basis(f, g, n)).matrix())}/{n + 2}' for n in NS])

log('## 2 tau = nodes x_0..x_n + one midpoint xb_k (M=N): cond(A), width(A^{-1})')
for f in FAM:
    for g in 'ur':
        row = []
        for n in NS:
            b = basis(f, g, n); x = b.x
            for k in (0, n // 2):
                tau = torch.sort(torch.cat([x, (0.5 * (x[k] + x[k + 1])).view(1)])).values
                A = b.eval(tau).detach()
                row.append(f'n={n},k={k}:cond={float(torch.linalg.cond(A)):.1e},'
                           f'w={width(torch.linalg.inv(A))}')
        log(f, g, *row)

log('## 3 Q2-b decay of A^{-1} (interp, uniform, n=40, row i=21): ratios vs predicted r')
for f in FAM:
    b = basis(f, 'u', 40); q = make_qi('interp', b)
    A = b.eval(q.points()).detach(); Ai = q.matrix(); i = 21
    a_, b_, c_ = float(A[i, i - 1]), float(A[i, i]), float(A[i, i + 1])
    r_pred = (-b_ + (b_ * b_ - 4 * a_ * c_) ** 0.5) / (2 * c_)
    fit = [float(Ai[i, i + d + 1] / Ai[i, i + d]) for d in (2, 5, 8)]
    log(f, f'A row (sub,diag,sup)=({a_:.6f},{b_:.6f},{c_:.6f}) r_pred={r_pred:.6f}',
        'ratios d=2,5,8:', ' '.join(f'{v:.6f}' for v in fit))

log('## 4 ||Lambda||_inf (max row abs sum), kinds', KINDS)
for f in FAM:
    for g in 'ur':
        row = []
        for n in NS:
            b = basis(f, g, n)
            row.append(f'n={n}:' + ','.join(
                f'{float(make_qi(k, b).matrix().abs().sum(1).max()):.3f}' for k in KINDS))
        log(f, g, *row)

log('## 5 Q2-c Schoenberg (Lambda=I): max|f-f_v|, f=1,rho,sigma; full [a,b] / interior [x_2,x_{n-2}]')
for f in FAM:
    for g in 'ur':
        row = []
        for n in NS:
            b = basis(f, g, n); q = make_qi('schoenberg', b)
            tf = torch.linspace(b.a, b.b, 4001, dtype=DT)
            E = (phi(b, tf) - b.eval(tf).detach() @ phi(b, q.points())).abs()
            inn = (tf >= b.x[2]) & (tf <= b.x[-3])
            row.append(f'n={n}:' + ','.join(
                f'{float(E[:, k].max()):.2e}/{float(E[inn, k].max()):.2e}' for k in range(3)))
        log(f, g, *row)

import q_check_a_part2  # noqa: E402
q_check_a_part2.run(log, basis, phi)
OUT.close()
