"""Criterion Q4 of the former gate (``minimal_kan.core.gate``, reproduction of phi) on ``minimal_kan.basis``.

Q4: max_i max_t |sum_j [a_j^N]_i omega_j(t) - phi_i(t)| / scale <= 1e-11 on 40 n points, a_j^N the coefficients
of phi in the basis.  Global coordinates first (a_j^N from the generating function at the extended nodes, taken
for the local frame and for the classical frame of the same space, the smaller error counts) unless the classical
a_j^N are not finite or exceed 1e3 in absolute value; then the local coordinates of the interval (shift to its
left node; the interval is the one the basis used for the point).  The former Q1 / Q2 / Q3 / Q6 checks are not ported: on the E8 scans only Q4 ever rejected (H at
kappa h = 1.247, n = 10, and 0.695, n = 20; the error 3.7e-11 / 3.4e-11 is that of the evaluation, not a defect
of the basis).  Ported to reproduce the number of evaluated scan points ``n_evals`` of the stored runs.
"""
from __future__ import annotations

import torch

from minimal_kan import basis as MB
from minimal_kan.basis.grid import extend_nodes

REPRO_TOL = 1e-11
AN_MAX = 1.0e3


def _an_global(gen, xg, n):
    jj = torch.arange(n + 2)
    i1, id_ = jj + 1, jj + 2
    Pg, Qg = gen.phi(xg, 0), gen.phi(xg, 1)
    Dg = torch.cross(Pg, Qg, dim=-1)
    num = (Dg[id_] * Pg[i1]).sum(-1)
    den = (Dg[id_] * Qg[i1]).sum(-1)
    return Pg[i1] - (num / den).unsqueeze(-1) * Qg[i1]


def _ok(M) -> bool:
    return bool(torch.isfinite(M).all()) and float(M.abs().max()) <= AN_MAX


def repro_err(basis: MB.MinimalSplineBasis, fam: str, value, dense: int = 40) -> float:
    n, a, b = basis.n, basis.a, basis.b
    with torch.no_grad():
        td = torch.linspace(a, b, dense * n + 1, dtype=torch.float64)[:-1]
        idx, W = basis.sparse(td)
        xg = extend_nodes(basis.x, 2)
        gens = [basis.gen]
        if fam == "T":
            gens.append(MB.Trig(float(value)))
        elif fam == "H":
            gens.append(MB.Hyp(float(value), float(value)))
        if _ok(_an_global(gens[-1], xg, n)):
            out = float("inf")
            for gen in gens:
                AN = _an_global(gen, xg, n)
                if not _ok(AN):
                    continue
                phi_t, sel, an_scale = gen.phi(td, 0), AN[idx], float(AN.abs().max())
                r = 0.0
                for i in range(3):
                    got = (W * sel[:, :, i]).sum(-1)
                    want = phi_t[:, i]
                    r = max(r, float((got - want).abs().max()) / max(1.0, float(want.abs().max()), an_scale))
                out = min(out, r)
            return out
        k = idx[:, 0]                       # interval of each point as the basis evaluated it
        c = xg[k + 2]
        node_idx = (k[:, None] + torch.arange(-1, 3)[None, :]) + 2
        un = xg[node_idx] - c[:, None]
        P, Q = basis.gen.phi(un, 0), basis.gen.phi(un, 1)
        D = torch.cross(P, Q, dim=-1)
        Pm, Qm, Dm = P[:, 0:3], Q[:, 0:3], D[:, 1:4]
        A_loc = Pm - ((Dm * Pm).sum(-1) / (Dm * Qm).sum(-1)).unsqueeze(-1) * Qm
        phi_u, an_scale = basis.gen.phi(td - c, 0), float(A_loc.abs().max())
        r = 0.0
        for i in range(3):
            got = (W * A_loc[:, :, i]).sum(-1)
            want = phi_u[:, i]
            r = max(r, float((got - want).abs().max()) / max(1.0, float(want.abs().max()), an_scale))
        return r
