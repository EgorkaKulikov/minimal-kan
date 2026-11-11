"""Self-test of the independent reference ``_ref/q_common.py`` (former q0_basis_selftest.py).

Checks, on uniform and random grids (n = 5, 12, 40) and six generating systems
(B, T2, T6, H2, H8, HPQ(1,2)): partition of unity, reproduction of phi by the chain
coefficients a_j (thm:repr), C^1 gluing at interior nodes, omega_j(x_j) = omega_j(x_{j+3}) = 0,
and for B agreement with the explicit quadratic B-spline formula (eq:omega-bspline, new-01).
Reference values: data/q0_basis_selftest.json.
"""
import json
from pathlib import Path

import pytest
from q_common import Basis, Gen, grid

DATA = Path(__file__).resolve().parent / 'data'
GENS = [('B', None), ('T', 2.0), ('T', 6.0), ('H', 2.0), ('H', 8.0), ('HPQ', (1.0, 2.0))]
CASES = [(kind, n) for kind in ('uniform', 'random') for n in (5, 12, 40)]
STORED = {(r['grid'], r['n'], r['gen']): r
          for r in json.loads((DATA / 'q0_basis_selftest.json').read_text())['records']}
# Thresholds: worst stored values (macOS arm64) are pu 3.3e-13, rep 2.2e-13, c1jump 1.6e-12
# (H8, random n=5), endzero 6.4e-17, bspline_err 1.2e-15. These are rounding-level quantities;
# the C^1 jump of H8 is amplified by cosh(8h) and depends on the platform libm (glibc gives
# 5.3e-11 for H8 random n=5), so its bound is 1e-10. Agreement with the stored values themselves
# is checked only on the reference platform (test_matches_stored_run).
TOL = dict(pu=1e-12, rep=1e-12, c1jump=1e-10, endzero=1e-15, bspline_err=1e-14)


def bspline_exact(x, j, t):
    X = lambda i: x[i + 2]  # noqa: E731
    if X(j) <= t < X(j + 1):
        return (t - X(j)) ** 2 / ((X(j + 1) - X(j)) * (X(j + 2) - X(j)))
    if X(j + 1) <= t < X(j + 2):
        return ((t - X(j)) ** 2 / (X(j + 2) - X(j))
                - (t - X(j + 1)) ** 2 * (X(j + 3) - X(j))
                / ((X(j + 2) - X(j + 1)) * (X(j + 3) - X(j + 1)))) / (X(j + 1) - X(j))
    if X(j + 2) <= t < X(j + 3):
        return (t - X(j + 3)) ** 2 / ((X(j + 3) - X(j + 1)) * (X(j + 3) - X(j + 2)))
    return 0.0


def selftest(kind, n, gk, gp):
    x = grid(n, kind=kind, mu=2.0, seed=n)
    ts = [x[2] + (x[n + 2] - x[2]) * (i + 0.5) / 997 for i in range(997)]
    B = Basis(x, Gen(gk, gp))
    pu = rep = jump = ends = bex = 0.0
    for t in ts:
        r = B.row(t)
        pu = max(pu, abs(sum(r) - 1))
        k = B.find(t)
        a = B.chain(k)
        ph = B.g.phi(t - B.cell(k)[0])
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
        L = {k - 3 + i: wl[i] for i in range(3)}
        R = {k - 2 + i: wr[i] for i in range(3)}
        Ld = {k - 3 + i: dl[i] for i in range(3)}
        Rd = {k - 2 + i: dr[i] for i in range(3)}
        for j in range(k - 3, k + 1):
            jump = max(jump, abs(L.get(j, 0) - R.get(j, 0)),
                       abs(Ld.get(j, 0) - Rd.get(j, 0)) * (x[3] - x[2]))
        ends = max(ends, abs(wr[2]), abs(wl[0]))  # omega_k(x_k), omega_{k-3}(x_k)
    return dict(pu=pu, rep=rep, c1jump=jump, endzero=ends, bspline_err=bex if gk == 'B' else None)


@pytest.mark.parametrize('kind,n', CASES)
@pytest.mark.parametrize('gk,gp', GENS)
def test_reference_basis_identities(kind, n, gk, gp):
    got = selftest(kind, n, gk, gp)
    for key, tol in TOL.items():
        if got[key] is None:
            continue
        assert got[key] <= tol, (key, got[key])


@pytest.mark.reference_platform
@pytest.mark.parametrize('kind,n', CASES)
@pytest.mark.parametrize('gk,gp', GENS)
def test_matches_stored_run(kind, n, gk, gp):
    # same computation as the stored run (macOS arm64): agreement to rounding level
    got = selftest(kind, n, gk, gp)
    ref = STORED[(kind, n, f'{gk}{gp}')]
    for key in TOL:
        if got[key] is None:
            continue
        assert abs(got[key] - ref[key]) <= max(1e-13, 1e-3 * ref[key]), (key, got[key], ref[key])
