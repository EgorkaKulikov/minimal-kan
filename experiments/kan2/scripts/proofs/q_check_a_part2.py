"""Q-a quick checks, part 2 (called from q_check_a.py; status draft)."""
import torch
from minimal_kan.kan2.qi import make_qi
DT = torch.float64


def run(log, basis, phi):
    log('## 6 Q1-a nodes (tau=x_0..x_n, Lambda=A^+), n=10: rank, |A L - I_M|, |L A - I_N|, ker A')
    for f in ('B', 'T2', 'H22'):
        for gr in 'ur':
            b = basis(f, gr, 10); q = make_qi('nodes', b)
            A = b.eval(q.points()).detach(); L = q.matrix()
            k = torch.linalg.svd(A).Vh[-1]; k = k / k.abs().max()
            log(f, gr, f'rank={int(torch.linalg.matrix_rank(L))}/N={b.n_basis}',
                f'AL-I={float((A @ L - torch.eye(A.shape[0], dtype=DT)).abs().max()):.1e}',
                f'LA-I={float((L @ A - torch.eye(b.n_basis, dtype=DT)).abs().max()):.2f}',
                'kerA=', ' '.join(f'{float(v):+.3f}' for v in k))

    log('## 7 Q3: GD identity, ker-Lambda invariance, d(v)=|(I-A L)v|, Adam; T2, u, n=10, K=30')
    g = torch.Generator().manual_seed(1)
    for kind in ('interp', 'theta'):
        b = basis('T2', 'u', 10); q = make_qi(kind, b); L = q.matrix()
        A = b.eval(q.points()).detach(); M, N = A.shape; IM = torch.eye(M, dtype=DT)
        ts = b.a + (b.b - b.a) * torch.rand(30, generator=g, dtype=DT)
        B = b.eval(ts).detach(); y = torch.sin(5 * ts)
        c0 = torch.randn(N, generator=g, dtype=DT); v0 = A @ c0
        gc = B.T @ (B @ c0 - y); gv = L.T @ gc; eta = 0.05
        gd = float((L @ (v0 - eta * gv) - (c0 - eta * L @ L.T @ gc)).abs().max())
        Pk = IM - torch.linalg.pinv(L) @ L
        P = A @ L
        v = v0.clone()
        for _ in range(200):
            v = v - eta * L.T @ (B.T @ (B @ (L @ v) - y))
        log(kind, f'M={M} N={N} |LA-I|={float((L @ A - torch.eye(N, dtype=DT)).abs().max()):.1e}',
            f'GD-identity={gd:.1e} |P_ker(v1-v0)|={float((Pk @ (eta * gv)).norm()):.1e}',
            f'|P^2-P|={float((P @ P - P).abs().max()):.1e} d(v0)={float(((IM - P) @ v0).norm()):.1e}',
            f'd(v_200)={float(((IM - P) @ v).norm()):.2e} |v_200|={float(v.norm()):.2e}')
        tf = torch.linspace(b.a, b.b, 2001, dtype=DT); Bf = b.eval(tf).detach()
        pv = torch.nn.Parameter(v0.clone()); pc = torch.nn.Parameter(c0.clone())
        for p, fwd in ((pv, lambda: L @ pv), (pc, lambda: pc)):
            opt = torch.optim.Adam([p], lr=1e-2); opt.zero_grad()
            (0.5 * ((B @ fwd() - y) ** 2).sum()).backward(); opt.step()
        with torch.no_grad():
            dc = L @ pv - pc
            log(kind, f'Adam 1 step lr=1e-2: |c(v1)-c1|_inf={float(dc.abs().max()):.2e}',
                f'sup|f_v1-f_c1|={float((Bf @ dc).abs().max()):.2e}',
                f'(|c1-c0|_inf={float((pc - c0).abs().max()):.1e})')

    log('## 8 Q5-a underdetermined LSQ (K=8 < N=22), T2 u n=20: GD from v=0 vs formulas')
    b = basis('T2', 'u', 20); ts = torch.linspace(0.05, 0.95, 8, dtype=DT)
    B = b.eval(ts).detach(); y = torch.cos(3 * ts)
    tf = torch.linspace(b.a, b.b, 2001, dtype=DT); Bf = b.eval(tf).detach()
    cmin = torch.linalg.pinv(B) @ y
    for kind in ('interp', 'theta'):
        L = make_qi(kind, b).matrix(); G = B @ L
        v = torch.zeros(L.shape[1], dtype=DT)
        eta = 1.0 / float(torch.linalg.matrix_norm(G, 2)) ** 2
        for _ in range(20000):
            v = v - eta * G.T @ (G @ v - y)
        cv = L @ v; LL = L @ L.T
        cf = LL @ B.T @ torch.linalg.solve(B @ LL @ B.T, y)
        log(kind, f'res={float((B @ cv - y).abs().max()):.1e}',
            f'|v-pinv(G)y|={float((v - torch.linalg.pinv(G) @ y).abs().max()):.1e}',
            f'|Lv-formula|={float((cv - cf).abs().max()):.1e}',
            f'|cv-cmin|_inf={float((cv - cmin).abs().max()):.2e}',
            f'sup|f_v-f_cmin|={float((Bf @ (cv - cmin)).abs().max()):.2e}',
            f'Q(cv)={float(cv @ torch.linalg.solve(LL, cv)):.4e} Q(cmin)={float(cmin @ torch.linalg.solve(LL, cmin)):.4e}')

    log('## 9 Q4-a penalty |Dv|^2, D lower bidiagonal (1,-1) invertible; theta, T2 u n=10')
    b = basis('T2', 'u', 10); L = make_qi('theta', b).matrix(); N, M = L.shape
    D = torch.eye(M, dtype=DT) - torch.diag(torch.ones(M - 1, dtype=DT), -1)
    Di = torch.linalg.inv(D); W = torch.linalg.inv(L @ Di @ Di.T @ L.T)
    c = torch.randn(N, generator=g, dtype=DT)
    vp = torch.linalg.pinv(L) @ c
    Z = torch.linalg.svd(L).Vh[N:].T
    z = torch.linalg.lstsq(D @ Z, -(D @ vp).unsqueeze(1)).solution.squeeze(1)
    val = float((D @ (vp + Z @ z)).norm() ** 2)
    log(f'min over ker Lambda={val:.10e} formula c^T(L(D^TD)^-1L^T)^-1c={float(c @ W @ c):.10e}')
    log(f'Tikhonov D=I: min|v|^2={float(vp.norm() ** 2):.10e} '
        f'c^T(LL^T)^-1c={float(c @ torch.linalg.solve(L @ L.T, c)):.10e}')
