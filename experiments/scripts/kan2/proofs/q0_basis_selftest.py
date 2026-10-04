#!/usr/bin/env python3
"""Самопроверка q_common: B против явной формулы eq:omega-bspline (new-01),
разбиение единицы, воспроизведение phi коэффициентами цепочки, C^1-склейка,
обнуление omega_j(x_j)=omega_j(x_{j+3})=0. Равномерные и случайные сетки."""
import math, sys, json
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from q_common import Gen, Basis, grid

GENS = [('B', None), ('T', 2.0), ('T', 6.0), ('H', 2.0), ('H', 8.0),
        ('HPQ', (1.0, 2.0))]


def bspline_exact(x, j, t):
    X = lambda i: x[i + 2]
    if X(j) <= t < X(j + 1):
        return (t - X(j)) ** 2 / ((X(j + 1) - X(j)) * (X(j + 2) - X(j)))
    if X(j + 1) <= t < X(j + 2):
        return ((t - X(j)) ** 2 / (X(j + 2) - X(j))
                - (t - X(j + 1)) ** 2 * (X(j + 3) - X(j))
                / ((X(j + 2) - X(j + 1)) * (X(j + 3) - X(j + 1)))) / (X(j + 1) - X(j))
    if X(j + 2) <= t < X(j + 3):
        return (t - X(j + 3)) ** 2 / ((X(j + 3) - X(j + 1)) * (X(j + 3) - X(j + 2)))
    return 0.0


def main():
    out = []
    for kind in ('uniform', 'random'):
        for n in (5, 12, 40):
            x = grid(n, kind=kind, mu=2.0, seed=n)
            ts = [x[2] + (x[n + 2] - x[2]) * (i + 0.5) / 997 for i in range(997)]
            for (gk, gp) in GENS:
                B = Basis(x, Gen(gk, gp))
                pu, rep, jump, ends, bex = 0.0, 0.0, 0.0, 0.0, 0.0
                for t in ts:
                    r = B.row(t)
                    pu = max(pu, abs(sum(r) - 1))
                    k = B.find(t)
                    a = B.chain(k)
                    s = B.cell(k)[0]
                    ph = B.g.phi(t - s)
                    for c in range(3):
                        val = sum(a[m][c] * r[m + 2] for m in (k - 2, k - 1, k))
                        rep = max(rep, abs(val - ph[c]) / (1 + abs(ph[c])))
                    if gk == 'B':
                        for j in range(-2, n - 1):
                            bex = max(bex, abs(r[j + 2] - bspline_exact(x, j, t)))
                for k in range(1, n):
                    _, wl = B.local(x[k + 2], 0, k - 1)
                    _, wr = B.local(x[k + 2], 0, k)
                    _, dl = B.local(x[k + 2], 1, k - 1)
                    _, dr = B.local(x[k + 2], 1, k)
                    # на ячейке k-1 активны j=k-3..k-1, на k: j=k-2..k
                    L = {k - 3 + i: wl[i] for i in range(3)}
                    R = {k - 2 + i: wr[i] for i in range(3)}
                    Ld = {k - 3 + i: dl[i] for i in range(3)}
                    Rd = {k - 2 + i: dr[i] for i in range(3)}
                    for j in range(k - 3, k + 1):
                        jump = max(jump, abs(L.get(j, 0) - R.get(j, 0)),
                                   abs(Ld.get(j, 0) - Rd.get(j, 0)) * (x[3] - x[2]))
                    ends = max(ends, abs(wr[2]))  # omega_k(x_k)
                    ends = max(ends, abs(wl[0]))  # omega_{k-3}(x_k)
                rec = dict(grid=kind, n=n, gen=f'{gk}{gp}', pu=pu, rep=rep,
                           c1jump=jump, endzero=ends,
                           bspline_err=bex if gk == 'B' else None)
                out.append(rec)
                print(rec)
    worst = {k: max(r[k] for r in out if r[k] is not None)
             for k in ('pu', 'rep', 'c1jump', 'endzero', 'bspline_err')}
    print('WORST', worst)
    json.dump(dict(records=out, worst=worst),
              open(__import__('os').path.abspath(__file__).rsplit('/', 4)[0] + '/raw/kan2/proofs/q0_basis_selftest.json', 'w'),
              indent=1)


if __name__ == '__main__':
    main()
