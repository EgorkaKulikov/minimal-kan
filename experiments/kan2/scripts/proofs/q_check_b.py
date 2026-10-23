#!/usr/bin/env python3
"""Q-b checks (role 03, draft): counterexample Q2-a(iii), block configurations.
Run from project root: python3 experiments/scripts/kan2/proofs/q_check_b.py
-> experiments/raw/kan2/proofs/q_check_b.txt"""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[4]   # repository root
import torch
from minimal_kan.kan2 import grids
from minimal_kan.kan2.basis import MinimalSplineBasis
from minimal_kan.kan2.families import Hyp
from minimal_kan.kan2.generating import Poly, Trig
from minimal_kan.kan2.qi import make_qi
torch.set_default_dtype(torch.float64)
OUT = open(R / 'experiments/raw/kan2/proofs/q_check_b.txt', 'w')
FAM = {'B': Poly, 'T2': lambda: Trig(2.0), 'H22': lambda: Hyp(2.0, 2.0)}


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s); OUT.write(s + '\n'); OUT.flush()


def basis(f, g, n):
    x = grids.uniform(n) if g == 'u' else grids.random_perturbed(n, seed=3)
    return MinimalSplineBasis(x, FAM[f]())


def cellpts(x, k, m):
    fr = {3: (0.2, 0.5, 0.8), 2: (0.3, 0.7), 1: (0.5,)}[m]
    return [float(x[k] + s * (x[k + 1] - x[k])) for s in fr]


def config(x, n, literal=False):
    """3 points in cells 0,3,6,...; fix-up in the last cell n-1 (n%3 != 1)."""
    ks = list(range(0, n, 3))
    tau = []
    for k in ks:
        tau += cellpts(x, k, 3)
    if not literal:
        r = n % 3  # columns left: r=0 -> n-2,n-1 ; r=2 -> n-1 ; r=1 -> none
        if r == 0:
            tau += cellpts(x, n - 1, 2)
        elif r == 2:
            tau += cellpts(x, n - 1, 1)
    return torch.tensor(sorted(tau))


def width(L, rel):
    thr = rel * float(L.abs().max()) if rel > 0 else 0.0
    return int((L.abs() > thr).sum(1).max())


def connect_viol(x, n, tau):
    """number of k=-1..n-1 with no tau in (x_k,x_{k+2}) cap [a,b]."""
    v = 0
    for k in range(-1, n):
        lo, hi = float(x[max(k, 0)]), float(x[min(k + 2, n)])
        v += int(not bool(((tau > lo) & (tau < hi)).any()))
    return v


def fsm(t):
    return torch.exp(t) * torch.sin(5 * t)


def qerr(b, tau, L):
    t = torch.linspace(0, 1, 2001)
    return float((fsm(t) - b.eval(t).detach() @ (L @ fsm(tau))).abs().max())


log('# q_check_b; grids u=uniform, r=random_perturbed(seed=3); cells k get points x_k+s*h_k')
log('## 1 literal Q2-a(iii) with n%3==0: 3 pts in cells 0,3,..,n-3 -> M vs N, rank A')
for f in FAM:
    for g in 'ur':
        row = []
        for n in (9, 18, 36):
            b = basis(f, g, n); tau = config(b.x, n, literal=True)
            A = b.eval(tau).detach()
            row.append(f'n={n}:M={A.shape[0]},N={A.shape[1]},rank={int(torch.linalg.matrix_rank(A))}')
        log(f, g, *row)
log('## 2 fixed configs (M=N): n%3==1 block-diag; n%3==0 +2 pts in cell n-1; n%3==2 +1 pt')
log('# fields: cond(A), width(A^-1) exact(>0)/rel1e-14, |LA-I|, |AL-I|, ||L||inf, conn.viol, qerr(cfg)/qerr(interp)/qerr(theta)')
for f in FAM:
    for g in 'ur':
        for n in (9, 10, 11, 18, 19, 20, 36, 37, 38):
            b = basis(f, g, n); tau = config(b.x, n)
            A = b.eval(tau).detach(); N = n + 2
            assert A.shape == (N, N), (A.shape, n)
            L = torch.linalg.inv(A)
            I = torch.eye(N)
            qi_i, qi_t = make_qi('interp', b), make_qi('theta', b)
            e_i = qerr(b, qi_i.points().detach(), qi_i.matrix().detach())
            e_t = qerr(b, qi_t.points().detach(), qi_t.matrix().detach())
            log(f, g, f'n={n}', f'cond={float(torch.linalg.cond(A)):.2e}',
                f'w={width(L, 0)}/{width(L, 1e-14)}',
                f'LA-I={float((L @ A - I).abs().max()):.1e}',
                f'AL-I={float((A @ L - I).abs().max()):.1e}',
                f'Linf={float(L.abs().sum(1).max()):.2f}',
                f'viol={connect_viol(b.x, n, tau)}',
                f'qerr={qerr(b, tau, L):.2e}/{e_i:.2e}/{e_t:.2e}')
log('## 3 random tau (M=N) satisfying connectivity: width(A^-1) exact/rel1e-14 (min,max over accepted)')
gen = torch.Generator().manual_seed(7)
for f in ('B', 'T2'):
    for n in (18, 36):
        b = basis(f, 'u', n); N = n + 2; we, wr, acc = [], [], 0
        for _ in range(400):
            tau = (torch.arange(N) + torch.rand(N, generator=gen)) / N  # stratified
            if connect_viol(b.x, n, tau) or len(set(tau.tolist())) < N:
                continue
            A = b.eval(tau).detach()
            if float(torch.linalg.cond(A)) > 1e10:
                continue
            L = torch.linalg.inv(A); acc += 1
            we.append(width(L, 0)); wr.append(width(L, 1e-14))
        log(f, f'n={n} N={N} accepted={acc}',
            f'exact=({min(we) if we else "-"},{max(we) if we else "-"})',
            f'rel=({min(wr) if wr else "-"},{max(wr) if wr else "-"})')
log('## 4 Q1-a nodes: kappa=ker A (max|.|=1), sum(kappa), LSQ residual of f=1 from F_Lambda (2001 pts)')
t = torch.linspace(0, 1, 2001)
for f in ('B', 'T2'):
    for g in 'ur':
        row = []
        for n in (10, 11):
            b = basis(f, g, n); A = b.eval(b.x).detach()
            kap = torch.linalg.svd(A).Vh[-1]; kap = kap / kap.abs().max()
            E = b.eval(t).detach() @ torch.linalg.pinv(A)
            sol = torch.linalg.lstsq(E, torch.ones(t.numel(), 1)).solution
            row.append(f'n={n}:sum(kap)={float(kap.sum()):+.3e},res1={float((E @ sol - 1).abs().max()):.2e}')
        log(f, g, *row)
log('## 5 Q3-a: lambda_max(L L^T G) vs lambda_max(L^T G L); GD on v from 0, 3000 steps, eta=s*2/lam; T2 u n=10 K=30')
b = basis('T2', 'u', 10); tk = torch.linspace(0.01, 0.99, 30)
Bm = b.eval(tk).detach(); G = Bm.T @ Bm; y = torch.cos(3 * tk)
for kind in ('theta', 'interp', 'schoenberg'):
    L = make_qi(kind, b).matrix().detach()
    lam = float(torch.linalg.eigvals(L @ L.T @ G).real.max())
    lamH = float(torch.linalg.eigvalsh(L.T @ G @ L).max())
    out = []
    for s in (0.98, 1.02):
        eta = s * 2 / lam; v = torch.zeros(L.shape[1])
        for _ in range(3000):
            v = v - eta * L.T @ (G @ (L @ v) - Bm.T @ y)
        out.append(f's={s}:|v|={float(v.norm()):.3e}')
    log(kind, f'lam(LLtG)={lam:.6e}', f'lam(LtGL)={lamH:.6e}', *out)
log('## 6 Q3-b: |L-pinv(A)|, |(I-P)L^T|, |P-P^T|, P=A L; T2 u n=10')
for kind in ('theta', 'interp'):
    q = make_qi(kind, b); L = q.matrix().detach(); A = b.eval(q.points().detach()).detach()
    P = A @ L; I = torch.eye(A.shape[0])
    log(kind, f'M={A.shape[0]}', f'|L-pinv(A)|={float((L - torch.linalg.pinv(A)).abs().max()):.2e}',
        f'|(I-P)L^T|={float(((I - P) @ L.T).abs().max()):.2e}', f'|P-P^T|={float((P - P.T).abs().max()):.2e}')
OUT.close()
