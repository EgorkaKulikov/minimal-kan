"""ES5 step 1 (former es5_deterministic.py): deterministic variants without training -- A3-spec(i), A3-B(i)
(S6-a start point) and A1-lsq, one record per (configuration, architecture) in the former raw format."""
from __future__ import annotations

import time

from ...common import pde_models as M
from ...common.pde_problems import Problem
from ...common.pde_train import metrics

BUILDS = {"A3-spec": ("i", lambda pb, X, lo, hi: M.s6a(pb, True, X, lo, hi)),
          "A3-B": ("i", lambda pb, X, lo, hi: M.s6a(pb, False, X, lo, hi)),
          "A1": ("lsq", lambda pb, X, lo, hi: M.fit_a1(pb, X))}


def run_det(task, par, arch):
    pb = Problem(task, par)
    Xtr, Xte = pb.train_points(), pb.test_grid()
    split = float((pb.u(Xte) - pb.usplit(Xte)).abs().max())
    lo2, hi2 = M.interval2(pb, Xtr)
    bh = pb.beta_h(M.N1)
    init, build = BUILDS[arch]
    ts = time.time()
    try:
        net = build(pb, Xtr, lo2, hi2)
        m = metrics(net, pb, Xte, Xtr, None if arch == "A1" else (lo2, hi2))
        st, err = "ok", None
    except Exception as ex:                     # noqa: BLE001
        m, st, err = {}, "error", repr(ex)
    oor = None if m.get("oor_frac") is None else m["oor_frac"] > 0.01
    return dict(exp="ES5", task=task, param=par, arch=arch, init=init, seed=None, mode="a",
                budget=None, replicate_kind="none", n1=8, n2=None if arch == "A1" else 8,
                **m, oor=oor, loss_final=None, n_step_calls=0, t_sec=time.time() - ts,
                t_kind="wall_clock", status=st, error=err,
                interval2=None if arch == "A1" else [lo2, hi2], split_err=split,
                alpha=pb.alpha, sup_raw=pb.sup_raw, beta_h=bh)
