"""One EC3 job (former run_ec3.one + ec3_io.D2 + edges1): build, train (Adam 3000 + 25 LBFGS calls),
metrics, D / S* / D_init / D_2 / D_floor / q; with ``edges`` the first-layer edge values on 201 uniform
points of each input interval (former --save-edges, EC3x / EX3 reruns)."""
from __future__ import annotations

import time

import numpy as np
import torch

from ...common import pde_train as T
from . import _common as C
from . import _nets as N

ARCH = {"21": 1, "221": 2, "241": 4}
DET = ("spec-i",)
NE = 201


def edges1(L1, w):
    """[q, p, i] = edge q <- input p at linspace(DOM[p], NE)[i]."""
    return np.stack([np.stack([C.edge(L1, q, p, torch.linspace(*C.DOM[p], NE, dtype=C.DT))
                               for p in range(len(C.DOM))]) for q in range(w)])


@torch.no_grad()
def D2(net, w, tg, s_star, Xte):
    """min over second-layer edges of d_aff to h_S on the node range (test grid image)."""
    Z = net.core[0](Xte * net.s + net.o).numpy()
    S = next(s for s in C.structures(tg, w) if s[0] == s_star)
    sfg = (C.F(Xte[:, 0]) + C.G(Xte[:, 1])).numpy()
    best = None
    for q in range(w):
        z = np.linspace(Z[:, q].min(), Z[:, q].max(), C.NPT)
        psi = C.edge(net.core[1], 0, q, torch.from_numpy(z))
        if S[2] == "sq":
            cols = [z, z * z]
        else:
            A = np.column_stack([sfg, np.ones_like(sfg)])
            (al, be), *_ = np.linalg.lstsq(A, Z[:, q], rcond=None)
            if abs(al) < 1e-8:
                continue
            u = (z - be) / al
            with np.errstate(over="ignore"):
                cols = {"sepE": [np.exp(-u)], "comp": [np.sin(u), np.cos(u)]}.get(tg, [u])
        d = C.dist(psi, cols)
        if d is not None:
            best = d if best is None else min(best, d)
    return best


def calib_synth():
    """(i) code check: max D over a c + b of exact components (P: 1.7 sin f - 1.2 cos f + 0.3)."""
    m = 0.0
    for tg in ("add", "sep", "sepE", "comp"):
        for w in (1, 2, 4):
            for _, comp, _ in C.structures(tg, w):
                for p, cs in comp.items():
                    t = C.pts(p)
                    cols = [c(t).numpy() for c in cs]
                    y = 0.3 + sum(k * c for k, c in zip((1.7, -1.2), cols))
                    m = max(m, C.dist(y, cols))
    return m


def one(tg, arch, var, seed, Xtr, Xte, lohi, edges=False, scale=1.0):
    """One record of the former raw format (plus ``_edges`` array when ``edges``)."""
    w, ts = ARCH[arch], time.time()
    det = var in DET or w == 1
    rec = dict(exp="EC3", target=tg, arch="[2,1]" if w == 1 else f"[2,{w},1]", variant=var,
               delta=N.VARS[var][1], seed=None if det else seed,
               replicate_kind="none" if det else "seeds", status="ok", error=None)
    try:
        net, pb = N.build(tg, w, var, seed, Xtr, *(lohi or (None, None)), scale=scale)
        L1 = net.core if w == 1 else net.core[0]
        if w > 1:
            rec["D_init"] = C.D_metric(L1, w, tg)["D"]
            if not det:
                rec["loss_final"], rec["n_step_calls"] = T.train(net, Xtr, pb.u(Xtr), 1)
        rec.update(T.metrics(net, pb, Xte, Xtr, lohi))
        rec.update(C.D_metric(L1, w, tg))
        if w > 1:
            rec["D_2"] = D2(net, w, tg, rec["S_star"], Xte)
        fl, by = C.D_floor(tg, w)
        rec.update(D_floor=fl, D_floor_by_S=by, q=rec["D"] / fl, success=rec["E"] <= C.OK_E)
        if edges:
            rec["_edges"] = edges1(L1, w)
    except Exception as ex:                                     # noqa: BLE001
        rec.update(status="error", error=repr(ex))
    rec["t_sec"], rec["t_kind"] = time.time() - ts, "wall_clock"
    return rec
