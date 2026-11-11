"""Depth pilot of the heterogeneous-edges study (former ``depth_pilot`` of ``run_e12_hetero.py``, H-B).

Training of a deep network on the additive target ``add_harm`` (both components in V_T): composition is
nonlinear in the coefficients, so the value depends on the epoch budget (a pilot, not a main result).
Schemes: 'uni-T' (T on every layer), 'uni-B' (B on every layer), 'hetero' (T on the first and last layer,
B inside).  Network: ``minimal_kan.nn.KAN`` with widths [2, 2, ..., 2, 1], one EdgeSpec per layer, no base
term, initialisation c ~ N(0, 0.1^2) drawn per layer from one generator seeded by the seed (former
``MinimalSplineKANLayer.reset_parameters``); full-batch Adam (lr 1e-2), 2000 epochs, MSE on 2000 points;
relative L2 error on 4000 test points.  Returns median / min / max over the seeds.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from minimal_kan.nn import KAN, EdgeSpec

from ._edges import SEED_FIT, SEED_TEST, generating, sample
from ._targets import A_LEFT, B_RIGHT, GAMMA_STAR, AdditiveTarget


def _edges(scheme: str, L: int, n: int) -> List[EdgeSpec]:
    out = []
    for li in range(L):
        if scheme == "uni-T":
            fam = "T"
        elif scheme == "uni-B":
            fam = "B"
        elif scheme == "hetero":
            fam = "B" if 0 < li < L - 1 else "T"
        else:
            raise ValueError(f"depth pilot: unknown scheme {scheme!r}")
        g = generating(fam, GAMMA_STAR if fam == "T" else None)
        out.append(EdgeSpec(g, n=n, a=A_LEFT, b=B_RIGHT))
    return out


def depth_pilot(target: AdditiveTarget, L: int, scheme: str, n: int = 10, epochs: int = 2000,
                lr: float = 1e-2, seeds: Sequence[int] = (1, 2, 3), n_train: int = 2000,
                n_test: int = 4000) -> Dict[str, float]:
    widths = [2] + [2] * (L - 1) + [1]
    u_tr, u_te = sample(2, n_train, SEED_FIT), sample(2, n_test, SEED_TEST)
    y_tr, y_te = target(u_tr), target(u_te)
    errs = []
    for sd in seeds:
        torch.manual_seed(int(sd))
        net = KAN(widths, _edges(scheme, L, n))
        net.reset_parameters(torch.Generator().manual_seed(int(sd)))
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        for _ in range(int(epochs)):
            opt.zero_grad()
            loss = ((net(u_tr).squeeze(-1) - y_tr) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            r = net(u_te).squeeze(-1) - y_te
            errs.append(float(torch.linalg.vector_norm(r) / torch.linalg.vector_norm(y_te)))
    errs.sort()
    return {"median": errs[len(errs) // 2], "min": errs[0], "max": errs[-1]}
