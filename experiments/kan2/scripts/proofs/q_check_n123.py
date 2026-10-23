#!/usr/bin/env python3
"""(N1)-(N3) for Q1-a(ii), audit r1 (role 03). Run from project root:
python3 experiments/scripts/kan2/proofs/q_check_n123.py
-> experiments/raw/kan2/proofs/q_check_n123.txt.
u_k = omega_{k-2}(x_k), w_k = omega_{k-1}(x_k), k = 0..n; q_{k-2} = u_k / w_k.
Lemma N(d): equal steps around x_k + reflection invariance => u_k = w_k = 1/2.
H13 = Hyp(1,3): invariant only under t -> -t (control; x_0 = 0)."""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[4]   # repository root
import torch
from minimal_kan.kan2 import grids
from minimal_kan.kan2.basis import MinimalSplineBasis
from minimal_kan.kan2.families import Hyp
from minimal_kan.kan2.generating import Poly, Trig
DT = torch.float64
OUT = open(R / 'experiments/raw/kan2/proofs/q_check_n123.txt', 'w')


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s); OUT.write(s + '\n'); OUT.flush()


FAM = {'B': Poly, 'T2': lambda: Trig(2.0), 'H22': lambda: Hyp(2.0, 2.0),
       'H13': lambda: Hyp(1.0, 3.0)}
GR = {'uni': grids.uniform, 'rnd': lambda n: grids.random_perturbed(n, seed=3)}
log('# u_k=om_{k-2}(x_k), w_k=om_{k-1}(x_k); dev=max|u-1/2|,|w-1/2|; q=u/w')
for n in (10, 11):
    for g, mk in GR.items():
        x = mk(n).to(DT)
        for f, F in FAM.items():
            b = MinimalSplineBasis(x, F())
            E = b.eval(x)
            k = torch.arange(n + 1)
            u, w = E[k, k], E[k, k + 1]
            q = u / w
            t = torch.linspace(float(x[0]), float(x[-1]), 2001, dtype=DT)
            pou = (b.eval(t).sum(1) - 1).abs().max().item()
            dev = torch.maximum((u - .5).abs(), (w - .5).abs())
            log(f'n={n} {g} {f}: PoU={pou:.1e} dev={dev.max().item():.1e} '
                f'dev(k=0,n)={dev[0].item():.1e},{dev[-1].item():.1e} '
                f'min|w|={w.abs().min().item():.3f} '
                f'min|u|={u.abs().min().item():.3f} '
                f'max|q-1|={(q - 1).abs().max().item():.1e}')
            if g == 'uni':
                h = float(x[1] - x[0])
                s = torch.linspace(float(x[1]), float(x[-1]), 2001, dtype=DT)
                A1, A0 = b.eval(s), b.eval(s - h)
                n2 = (A1[:, 1:] - A0[:, :-1]).abs().max().item()
                log(f'   (N2) max|om_(j+1)(t)-om_j(t-h)|, t in [x1,xn]: {n2:.1e}')
OUT.close()
