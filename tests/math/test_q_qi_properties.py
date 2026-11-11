"""Quasi-interpolation operators: thm:Q-class, thm:Q-precond, prop. rem:Q-defect, cor:Q-penalty
(new-kan2 sec6-qi-theory.tex). Former q_check_a.py + q_check_a_part2.py and q_check_b.py.

Each section rebuilds the report lines of the former script and compares them with the stored output
(data/q_check_a.txt, data/q_check_b.txt) number by number (see _stored.py); the claims used by the
manuscript are asserted explicitly as well. Library: minimal_kan.basis, minimal_kan.fit.qi.
"""
import re

import pytest
import torch
from _stored import assert_lines, stored_lines

from minimal_kan.basis import Hyp, MinimalSplineBasis, Poly, Trig, grid as grids
from minimal_kan.fit.qi import KINDS, make_qi

DT = torch.float64
FAM = {'B': Poly, 'T2': lambda: Trig(2.0), 'H22': lambda: Hyp(2.0, 2.0)}
NS = (10, 20, 40)


def basis(f, g, n):
    x = grids.uniform(n) if g in ('u', 'uni') else grids.random_perturbed(n, seed=3)
    return MinimalSplineBasis(x, FAM[f]())


def width(L, rel=1e-14):
    thr = rel * float(L.abs().max()) if rel > 0 else 0.0
    return int((L.abs() > thr).sum(1).max())


def phi(b, t):
    P = b.gen.phi(t)
    return P if (P.shape[-1] == 3 and P.shape[0] == t.numel()) else P.T


def A_stored(sec):
    return stored_lines('q_check_a.txt', sec, '##')


# ------------------------------------------------------------------ q_check_a part 1
def test_interp_operator_is_not_local():
    """thm:Q-class(iii): Lambda = Omega^{-1} for interpolation at nodes+midpoints has full rows."""
    got = [' '.join([f, g] + [f'n={n}:{width(make_qi("interp", basis(f, g, n)).matrix())}/{n + 2}'
                              for n in NS]) for f in FAM for g in 'ur']
    assert_lines(got, A_stored('## 1 interp'))


def test_nodes_plus_one_midpoint_condition_and_width():
    got = []
    for f in FAM:
        for g in 'ur':
            row = []
            for n in NS:
                b = basis(f, g, n)
                x = b.x
                for k in (0, n // 2):
                    tau = torch.sort(torch.cat([x, (0.5 * (x[k] + x[k + 1])).view(1)])).values
                    A = b.eval(tau).detach()
                    row.append(f'n={n},k={k}:cond={float(torch.linalg.cond(A)):.1e},'
                               f'w={width(torch.linalg.inv(A))}')
            got.append(' '.join([f, g] + row))
    assert_lines(got, A_stored('## 2 tau'))


def test_interp_inverse_decays_geometrically():
    """Rows of A^{-1} (tridiagonal Toeplitz interior) decay with the root r of c r^2 + b r + a = 0."""
    got = []
    for f in FAM:
        b = basis(f, 'u', 40)
        q = make_qi('interp', b)
        A = b.eval(q.points()).detach()
        Ai = q.matrix()
        i = 21
        a_, b_, c_ = float(A[i, i - 1]), float(A[i, i]), float(A[i, i + 1])
        r_pred = (-b_ + (b_ * b_ - 4 * a_ * c_) ** 0.5) / (2 * c_)
        fit = [float(Ai[i, i + d + 1] / Ai[i, i + d]) for d in (2, 5, 8)]
        assert max(abs(v - r_pred) for v in fit) < 1e-9
        got.append(' '.join([f, f'A row (sub,diag,sup)=({a_:.6f},{b_:.6f},{c_:.6f}) r_pred={r_pred:.6f}',
                             'ratios d=2,5,8:', ' '.join(f'{v:.6f}' for v in fit)]))
    assert_lines(got, A_stored('## 3 Q2-b'))


def test_operator_norms():
    got = []
    for f in FAM:
        for g in 'ur':
            row = []
            for n in NS:
                b = basis(f, g, n)
                norms = [float(make_qi(k, b).matrix().abs().sum(1).max()) for k in KINDS]
                assert abs(norms[1] - 1) < 1e-12           # Schoenberg: Lambda = I
                row.append(f'n={n}:' + ','.join(f'{v:.3f}' for v in norms))
            got.append(' '.join([f, g] + row))
    assert_lines(got, A_stored('## 4'))


def test_schoenberg_reproduces_constants_only():
    """Lambda = I reproduces 1 (partition of unity) but not rho, sigma (Q2-c)."""
    got = []
    for f in FAM:
        for g in 'ur':
            row = []
            for n in NS:
                b = basis(f, g, n)
                q = make_qi('schoenberg', b)
                tf = torch.linspace(b.a, b.b, 4001, dtype=DT)
                E = (phi(b, tf) - b.eval(tf).detach() @ phi(b, q.points())).abs()
                inn = (tf >= b.x[2]) & (tf <= b.x[-3])
                assert float(E[:, 0].max()) < 1e-14 and float(E[:, 2].max()) > 1e-2
                row.append(f'n={n}:' + ','.join(
                    f'{float(E[:, k].max()):.2e}/{float(E[inn, k].max()):.2e}' for k in range(3)))
            got.append(' '.join([f, g] + row))
    assert_lines(got, A_stored('## 5 Q2-c'))


# ------------------------------------------------------------------ q_check_a part 2
def test_nodal_operator_rank_deficient():
    """thm:Q-class(ii): nodes x_0..x_n give rank n+1 < n+2; ker Omega alternates on uniform grids."""
    got = []
    for f in FAM:
        for gr in 'ur':
            b = basis(f, gr, 10)
            q = make_qi('nodes', b)
            A = b.eval(q.points()).detach()
            L = q.matrix()
            k = torch.linalg.svd(A).Vh[-1]
            k = k / k.abs().max()
            assert int(torch.linalg.matrix_rank(L)) == b.n_basis - 1
            got.append(' '.join([f, gr, f'rank={int(torch.linalg.matrix_rank(L))}/N={b.n_basis}',
                                 f'AL-I={float((A @ L - torch.eye(A.shape[0], dtype=DT)).abs().max()):.1e}',
                                 f'LA-I={float((L @ A - torch.eye(b.n_basis, dtype=DT)).abs().max()):.2f}',
                                 'kerA=', ' '.join(f'{float(v):+.3f}' for v in k)]))
    # sign of the kernel vector is arbitrary: compare up to a global sign
    ref = A_stored('## 6')
    flip = lambda s: s.split('kerA=')[0] + 'kerA=' + ' '.join(  # noqa: E731
        ('-' + v[1:] if v[0] == '+' else '+' + v[1:]) for v in s.split('kerA= ')[1].split())
    got = [g if g.split('kerA= ')[1].split()[0][0] == r.split('kerA= ')[1].split()[0][0] else flip(g)
           for g, r in zip(got, ref)]
    assert_lines(got, ref)


def test_gd_in_nodal_values_is_preconditioned_gd():
    """thm:Q-precond(i),(ii); defect d(v)=|(I-Omega Lambda)v| (def:Q-defect); one Adam step is NOT
    equivalent (the identity is specific to GD)."""
    g = torch.Generator().manual_seed(1)
    got = []
    for kind in ('interp', 'theta'):
        b = basis('T2', 'u', 10)
        q = make_qi(kind, b)
        L = q.matrix()
        A = b.eval(q.points()).detach()
        M, N = A.shape
        IM = torch.eye(M, dtype=DT)
        ts = b.a + (b.b - b.a) * torch.rand(30, generator=g, dtype=DT)
        B = b.eval(ts).detach()
        y = torch.sin(5 * ts)
        c0 = torch.randn(N, generator=g, dtype=DT)
        v0 = A @ c0
        gc = B.T @ (B @ c0 - y)
        gv = L.T @ gc
        eta = 0.05
        gd = float((L @ (v0 - eta * gv) - (c0 - eta * L @ L.T @ gc)).abs().max())
        Pk = IM - torch.linalg.pinv(L) @ L
        P = A @ L
        v = v0.clone()
        for _ in range(200):
            v = v - eta * L.T @ (B.T @ (B @ (L @ v) - y))
        kerp = float((Pk @ (eta * gv)).norm())
        assert gd < 1e-13 and kerp < 1e-13 and float((P @ P - P).abs().max()) < 1e-14
        if kind == 'interp':  # M = N: P = I, so d(v) is pure rounding, also along the diverging run
            assert float(((IM - P) @ v).norm()) < 1e-13 * float(v.norm())
        got.append(' '.join([kind, f'M={M} N={N} |LA-I|={float((L @ A - torch.eye(N, dtype=DT)).abs().max()):.1e}',
                             f'GD-identity={gd:.1e} |P_ker(v1-v0)|={kerp:.1e}',
                             f'|P^2-P|={float((P @ P - P).abs().max()):.1e} d(v0)={float(((IM - P) @ v0).norm()):.1e}',
                             f'd(v_200)={float(((IM - P) @ v).norm()):.2e} |v_200|={float(v.norm()):.2e}']))
        tf = torch.linspace(b.a, b.b, 2001, dtype=DT)
        Bf = b.eval(tf).detach()
        pv = torch.nn.Parameter(v0.clone())
        pc = torch.nn.Parameter(c0.clone())
        for prm, fwd in ((pv, lambda: L @ pv), (pc, lambda: pc)):
            opt = torch.optim.Adam([prm], lr=1e-2)
            opt.zero_grad()
            (0.5 * ((B @ fwd() - y) ** 2).sum()).backward()
            opt.step()
        with torch.no_grad():
            dc = L @ pv - pc
            assert float(dc.abs().max()) > 1e-2
            got.append(' '.join([kind, f'Adam 1 step lr=1e-2: |c(v1)-c1|_inf={float(dc.abs().max()):.2e}',
                                 f'sup|f_v1-f_c1|={float((Bf @ dc).abs().max()):.2e}',
                                 f'(|c1-c0|_inf={float((pc - c0).abs().max()):.1e})']))
    # interp with eta=0.05 diverges (|v_200| ~ 1e101, compared to 2 printed digits); its d(v_200) ~ 1e86 is
    # rounding of that run (5e-16 relative, asserted above) and is masked in the line comparison.
    ref = A_stored('## 7')
    mask = lambda s: re.sub(r'd\(v_200\)=\S+', 'd(v_200)=*', s) if s.startswith('interp M=') else s  # noqa: E731
    assert_lines([mask(s) for s in got], [mask(s) for s in ref], slack=2.0)


def test_underdetermined_lsq_implicit_bias():
    """cor:Q-bias: GD from v=0 converges to c = L L^T B^T (B L L^T B^T)^{-1} y, the minimiser of
    c^T (L L^T)^{-1} c, not the min-norm c."""
    b = basis('T2', 'u', 20)
    ts = torch.linspace(0.05, 0.95, 8, dtype=DT)
    B = b.eval(ts).detach()
    y = torch.cos(3 * ts)
    tf = torch.linspace(b.a, b.b, 2001, dtype=DT)
    Bf = b.eval(tf).detach()
    cmin = torch.linalg.pinv(B) @ y
    got = []
    for kind in ('interp', 'theta'):
        L = make_qi(kind, b).matrix()
        G = B @ L
        v = torch.zeros(L.shape[1], dtype=DT)
        eta = 1.0 / float(torch.linalg.matrix_norm(G, 2)) ** 2
        for _ in range(20000):
            v = v - eta * G.T @ (G @ v - y)
        cv = L @ v
        LL = L @ L.T
        cf = LL @ B.T @ torch.linalg.solve(B @ LL @ B.T, y)
        Qv, Qm = float(cv @ torch.linalg.solve(LL, cv)), float(cmin @ torch.linalg.solve(LL, cmin))
        assert float((cv - cf).abs().max()) < 1e-12 and Qv < Qm
        got.append(' '.join([kind, f'res={float((B @ cv - y).abs().max()):.1e}',
                             f'|v-pinv(G)y|={float((v - torch.linalg.pinv(G) @ y).abs().max()):.1e}',
                             f'|Lv-formula|={float((cv - cf).abs().max()):.1e}',
                             f'|cv-cmin|_inf={float((cv - cmin).abs().max()):.2e}',
                             f'sup|f_v-f_cmin|={float((Bf @ (cv - cmin)).abs().max()):.2e}',
                             f'Q(cv)={Qv:.4e} Q(cmin)={Qm:.4e}']))
    assert_lines(got, A_stored('## 8'))


def test_penalty_formula():
    """cor:Q-penalty: min over ker Lambda of |D v|^2 = c^T (L (D^T D)^{-1} L^T)^{-1} c (and D = I)."""
    g = torch.Generator().manual_seed(1)
    for _ in range(2):  # advance the generator as in the former script (sections 7)
        torch.rand(30, generator=g, dtype=DT)
        torch.randn(12, generator=g, dtype=DT)
    b = basis('T2', 'u', 10)
    L = make_qi('theta', b).matrix()
    N, M = L.shape
    D = torch.eye(M, dtype=DT) - torch.diag(torch.ones(M - 1, dtype=DT), -1)
    Di = torch.linalg.inv(D)
    W = torch.linalg.inv(L @ Di @ Di.T @ L.T)
    c = torch.randn(N, generator=g, dtype=DT)
    vp = torch.linalg.pinv(L) @ c
    Z = torch.linalg.svd(L).Vh[N:].T
    z = torch.linalg.lstsq(D @ Z, -(D @ vp).unsqueeze(1)).solution.squeeze(1)
    val = float((D @ (vp + Z @ z)).norm() ** 2)
    tik = float(c @ torch.linalg.solve(L @ L.T, c))
    assert abs(val - float(c @ W @ c)) < 1e-10 * val
    assert abs(float(vp.norm() ** 2) - tik) < 1e-10 * tik
    got = [f'min over ker Lambda={val:.10e} formula c^T(L(D^TD)^-1L^T)^-1c={float(c @ W @ c):.10e}',
           f'Tikhonov D=I: min|v|^2={float(vp.norm() ** 2):.10e} c^T(LL^T)^-1c={tik:.10e}']
    assert_lines(got, A_stored('## 9'))


# ------------------------------------------------------------------ q_check_b
def cellpts(x, k, m):
    fr = {3: (0.2, 0.5, 0.8), 2: (0.3, 0.7), 1: (0.5,)}[m]
    return [float(x[k] + s * (x[k + 1] - x[k])) for s in fr]


def config(x, n, literal=False):
    """3 points in cells 0,3,6,...; fix-up in the last cell n-1 (n%3 != 1)."""
    tau = []
    for k in range(0, n, 3):
        tau += cellpts(x, k, 3)
    if not literal:
        r = n % 3
        if r == 0:
            tau += cellpts(x, n - 1, 2)
        elif r == 2:
            tau += cellpts(x, n - 1, 1)
    return torch.tensor(sorted(tau), dtype=DT)


def connect_viol(x, n, tau):
    v = 0
    for k in range(-1, n):
        lo, hi = float(x[max(k, 0)]), float(x[min(k + 2, n)])
        v += int(not bool(((tau > lo) & (tau < hi)).any()))
    return v


def qerr(b, tau, L):
    t = torch.linspace(0, 1, 2001, dtype=DT)
    fsm = lambda s: torch.exp(s) * torch.sin(5 * s)  # noqa: E731
    return float((fsm(t) - b.eval(t).detach() @ (L @ fsm(tau))).abs().max())


def B_stored(sec):
    return stored_lines('q_check_b.txt', sec, '##')


def test_literal_three_cell_config_needs_fixup():
    """thm:Q-class(iv) needs n = 1 mod 3: for n = 0 mod 3 the literal block config has M = n < n+2."""
    got = []
    for f in FAM:
        for g in 'ur':
            row = []
            for n in (9, 18, 36):
                A = basis(f, g, n).eval(config(basis(f, g, n).x, n, literal=True)).detach()
                assert A.shape == (n, n + 2) and int(torch.linalg.matrix_rank(A)) == n
                row.append(f'n={n}:M={A.shape[0]},N={A.shape[1]},rank={int(torch.linalg.matrix_rank(A))}')
            got.append(' '.join([f, g] + row))
    assert_lines(got, B_stored('## 1 literal'))


def test_block_configs_local_and_exact():
    """thm:Q-class(iv): n = 1 mod 3 gives block-diagonal Omega, width 3; the fixed-up configs stay local."""
    ref = [s for s in stored_lines('q_check_b.txt', '## 2 fixed', '## 3') if not s.startswith('#')]
    got = []
    for f in FAM:
        for g in 'ur':
            for n in (9, 10, 11, 18, 19, 20, 36, 37, 38):
                b = basis(f, g, n)
                tau = config(b.x, n)
                A = b.eval(tau).detach()
                N = n + 2
                assert A.shape == (N, N)
                L = torch.linalg.inv(A)
                Id = torch.eye(N, dtype=DT)
                if n % 3 == 1:
                    assert width(L, 0) == 3
                qi_i, qi_t = make_qi('interp', b), make_qi('theta', b)
                e_i = qerr(b, qi_i.points().detach(), qi_i.matrix().detach())
                e_t = qerr(b, qi_t.points().detach(), qi_t.matrix().detach())
                got.append(' '.join([f, g, f'n={n}', f'cond={float(torch.linalg.cond(A)):.2e}',
                                     f'w={width(L, 0)}/{width(L, 1e-14)}',
                                     f'LA-I={float((L @ A - Id).abs().max()):.1e}',
                                     f'AL-I={float((A @ L - Id).abs().max()):.1e}',
                                     f'Linf={float(L.abs().sum(1).max()):.2f}',
                                     f'viol={connect_viol(b.x, n, tau)}',
                                     f'qerr={qerr(b, tau, L):.2e}/{e_i:.2e}/{e_t:.2e}']))
    assert_lines(got, ref)


@pytest.mark.slow
def test_random_connected_configs_not_local():
    """Connectivity alone does not give locality: random tau give inverse rows up to the full width."""
    gen = torch.Generator().manual_seed(7)
    got = []
    for f in ('B', 'T2'):
        for n in (18, 36):
            b = basis(f, 'u', n)
            N = n + 2
            we, wr, acc = [], [], 0
            for _ in range(400):
                tau = (torch.arange(N, dtype=DT) + torch.rand(N, generator=gen, dtype=DT)) / N
                if connect_viol(b.x, n, tau) or len(set(tau.tolist())) < N:
                    continue
                A = b.eval(tau).detach()
                if float(torch.linalg.cond(A)) > 1e10:
                    continue
                L = torch.linalg.inv(A)
                acc += 1
                we.append(width(L, 0))
                wr.append(width(L, 1e-14))
            got.append(' '.join([f, f'n={n} N={N} accepted={acc}', f'exact=({min(we)},{max(we)})',
                                 f'rel=({min(wr)},{max(wr)})']))
    assert_lines(got, B_stored('## 3 random'))


def test_nodal_space_contains_constants_iff_kernel_sums_to_zero():
    """thm:Q-class(ii): F_Lambda has dim n+1; 1 is in F_Lambda iff sum(kappa) = 0 (uniform even n)."""
    t = torch.linspace(0, 1, 2001, dtype=DT)
    got = []
    for f in ('B', 'T2'):
        for g in 'ur':
            row = []
            for n in (10, 11):
                b = basis(f, g, n)
                A = b.eval(b.x).detach()
                kap = torch.linalg.svd(A).Vh[-1]
                kap = kap / kap.abs().max()
                kap = kap * (1 if float(kap[-1]) > 0 else -1)   # stored sign convention: kappa_{n-1} = +1
                E = b.eval(t).detach() @ torch.linalg.pinv(A)
                sol = torch.linalg.lstsq(E, torch.ones(t.numel(), 1, dtype=DT)).solution
                row.append(f'n={n}:sum(kap)={float(kap.sum()):+.3e},res1={float((E @ sol - 1).abs().max()):.2e}')
            got.append(' '.join([f, g] + row))
    assert_lines(got, B_stored('## 4 Q1-a'))


def test_step_bound_two_over_lambda_max():
    """thm:Q-precond(iii): eigenvalues of L L^T G and L^T G L coincide; eta = 0.98*2/lam converges,
    1.02*2/lam diverges."""
    b = basis('T2', 'u', 10)
    tk = torch.linspace(0.01, 0.99, 30, dtype=DT)
    Bm = b.eval(tk).detach()
    G = Bm.T @ Bm
    y = torch.cos(3 * tk)
    got = []
    for kind in ('theta', 'interp', 'schoenberg'):
        L = make_qi(kind, b).matrix().detach()
        lam = float(torch.linalg.eigvals(L @ L.T @ G).real.max())
        lamH = float(torch.linalg.eigvalsh(L.T @ G @ L).max())
        assert abs(lam - lamH) < 1e-10 * lam
        out = []
        for s in (0.98, 1.02):
            eta = s * 2 / lam
            v = torch.zeros(L.shape[1], dtype=DT)
            for _ in range(3000):
                v = v - eta * L.T @ (G @ (L @ v) - Bm.T @ y)
            assert (float(v.norm()) < 10) == (s < 1)
            out.append(f's={s}:|v|={float(v.norm()):.3e}')
        got.append(' '.join([kind, f'lam(LLtG)={lam:.6e}', f'lam(LtGL)={lamH:.6e}'] + out))
    # the diverging runs (|v| ~ 1e49..1e50) are compared to the order of magnitude only
    ref = B_stored('## 5 Q3-a')
    cut = lambda s: s.split(' s=1.02')[0]  # noqa: E731
    assert_lines([cut(s) for s in got], [cut(s) for s in ref])
    for g_, r_ in zip(got, ref):
        a, b_ = float(g_.split('s=1.02:|v|=')[1]), float(r_.split('s=1.02:|v|=')[1])
        assert 0.1 < a / b_ < 10, (a, b_)


def test_projector_symmetric_only_for_pseudoinverse():
    """prop. rem:Q-defect(iii): Omega Lambda symmetric iff Lambda = Omega^+ (interp yes, theta no)."""
    b = basis('T2', 'u', 10)
    got = []
    for kind in ('theta', 'interp'):
        q = make_qi(kind, b)
        L = q.matrix().detach()
        A = b.eval(q.points().detach()).detach()
        P = A @ L
        Id = torch.eye(A.shape[0], dtype=DT)
        got.append(' '.join([kind, f'M={A.shape[0]}', f'|L-pinv(A)|={float((L - torch.linalg.pinv(A)).abs().max()):.2e}',
                             f'|(I-P)L^T|={float(((Id - P) @ L.T).abs().max()):.2e}',
                             f'|P-P^T|={float((P - P.T).abs().max()):.2e}']))
    assert_lines(got, B_stored('## 6 Q3-b'))
