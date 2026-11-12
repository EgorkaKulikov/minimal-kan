"""Synthetic protocols T-ML-3, T-ML-3-rest, T-ML-6, T-ML-8 (former experiments/paper-ml/common/gk_*).

Task ``synthetic-jobs``: the job plan of a former protocol script (``task_params.protocol``: tml8 | tml6 |
tml3) is enumerated job by job; a job is a sequential task with a single step (0), so that stored records
of the former format (``task_params.legacy_raw``, read in place) take part in ``mkbench analyse`` and
``mkbench resample``.  A record keeps the former job dict in ``node`` and the former result dict in
``metrics`` (same keys as the published raw rows), so the ported analyses read both alike.

Everything is built on ``minimal_kan.{basis,nn,baselines}`` and ``minimal_kan_bench`` (training loop
``training.train`` = former ``gk_harness.train_tol``; data ``tasks.regression.make_data`` = former
``gk_harness.make_data``; targets ``targets`` = former ``gk_targets``).  Variants of the former harness:
B, T, H, EP, ET (minimal splines, n + 2 coefficients per edge), controls ``cheb`` (Chebyshev, n + 2) and
``cubicB`` (cubic B-splines, n + 3).  Labels of ``methods`` in the config are these variant names.

Registered here: task ``synthetic-jobs``; methods ``minimal-kan-mixed`` (one family per input, former
heterogeneous MinimalSplineKAN) and ``tml-lsq`` (placeholder label of the deterministic least-squares
records); targets ``f_EP<+d>``, ``f_ET<+d>``, ``f_H<+d>`` (detuned, s = (1 + d) s*).
"""
from __future__ import annotations

from ...common._lib_internals import edge_slots

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ...methods import build_method, generating_for
from ...registry import REGISTRY, register
from ...targets import Target, get_target
from ...tasks.base import Cell, Task
from ...tasks.regression import make_data
from ...training import train

F64 = torch.float64
DATA_SEED = 20261001
SPLINE_FAMILIES = ("B", "T", "H", "EP", "ET")
CONTROLS = ("cheb", "cubicB")
VARIANTS = SPLINE_FAMILIES + CONTROLS
REFERENCE = {"T": {"gamma": 3.0}, "H": {"kappa": 3.0}, "EP": {"p": 1.0, "q": 3.0},
             "ET": {"mu": 1.0, "gamma": 1.4}}

# -- detuned targets (former run_tml8_ep_et.detuned_target and the T / H references) -------------
_DETUNED: Dict[str, Target] = {}


def _parse_detuned(name: str) -> Optional[Tuple[str, float]]:
    for fam in ("EP", "ET", "H"):
        pre = f"f_{fam}"
        if name.startswith(pre) and name[len(pre):len(pre) + 1] in "+-" and len(name) > len(pre) + 1:
            try:
                return fam, float(name[len(pre):])
            except ValueError:
                return None
    return None


def detuned_target(name: str) -> Target:
    """f_EP<d> = 0.3 + e^{-pt} - 0.6 e^{-qt}, (p, q) = (1 + d)(1, 3); f_ET<d> = e^{-mu t} sin(g t + 0.4),
    (mu, g) = (1 + d)(1, 1.4); f_H<d> = sinh(3(1 + d)t).  Normalised like every target (sup = 1)."""
    if name in _DETUNED:
        return _DETUNED[name]
    fam, d = _parse_detuned(name)
    if fam == "ET":
        mu, g = 1.0 * (1 + d), 1.4 * (1 + d)
        tg = Target(f"f_ET{d:+.2f}", 1, lambda t: torch.exp(-mu * t) * torch.sin(g * t + 0.4),
                    formula=f"e^(-{mu:g}t) sin({g:g}t + 0.4)")
    elif fam == "EP":
        p, q = 1.0 * (1 + d), 3.0 * (1 + d)
        tg = Target(f"f_EP{d:+.2f}", 1, lambda t: 0.3 + torch.exp(-p * t) - 0.6 * torch.exp(-q * t),
                    formula=f"0.3 + e^(-{p:g}t) - 0.6 e^(-{q:g}t)")
    else:
        w = 3.0 * (1 + d)
        tg = Target(f"f_H{d:+.2f}", 1, lambda t: torch.sinh(w * t))
    _DETUNED[name] = tg
    return tg


REGISTRY.add_pattern("target", lambda n: _parse_detuned(n) is not None, detuned_target,
                     doc="f_EP<+d> / f_ET<+d> / f_H<+d>: detuned EP, ET, H targets, s = (1 + d) s*")


def target(name: str) -> Target:
    return detuned_target(name) if _parse_detuned(name) else get_target(name)


def data_tuple(tgt: Target, n_train: int = 1000, n_test: int = 2000, seed: int = DATA_SEED):
    d = make_data(tgt, seed, n_train, n_test)
    return d["x_tr"], d["y_tr"], d["x_te"], d["y_te"]


def data_dict(tup) -> Dict[str, torch.Tensor]:
    return {"x_tr": tup[0], "y_tr": tup[1], "x_te": tup[2], "y_te": tup[3]}


# -- models of the former harness variants (on the library) ---------------------------------------
def model_for(variant: str, widths: Sequence[int], n: int,
              shape: Optional[Dict[str, float]] = None) -> torch.nn.Module:
    """Network of a former gk_harness variant; all edges share one configuration (use_base False)."""
    widths = [int(w) for w in widths]
    if variant in SPLINE_FAMILIES:
        try:
            return build_method("minimal-kan", widths, {"family": variant, "n": int(n), **(shape or {})})
        except ValueError as e:
            if variant != "EP" or "Wronskian check failed" not in str(e):
                raise
        # EP: W = -pq(q - p) e^{-(p+q)t} never vanishes, but the library's NUMERIC check refuses a dynamic
        # range |W|min / |W|max <= 1e-12 on the extended grid (e.g. (p, q) = (4, 8) on [-1.2, 1.2]:
        # e^{-28.8}).  The former core basis built such candidates (RQ2 grid of T-ML-8); same network,
        # check off.
        from minimal_kan import nn as N
        g = generating_for("EP", **(shape or {}))
        return N.KAN(widths, N.EdgeSpec(g, n=int(n), a=-1.0, b=1.0, param="coef", check=False), base=None)
    if variant == "cheb":
        return build_method("chebyshev-kan", widths, {"n_basis": int(n) + 2})
    if variant == "cubicB":
        return build_method("bspline-kan", widths, {"grid_size": int(n), "order": 3})
    if variant == "TET":
        return build_method("minimal-kan-mixed", widths, {"families": ["T", "ET"], "n": int(n)})
    raise ValueError(f"unknown variant {variant!r}")


@register("method", "minimal-kan-mixed",
          doc="KAN on minimal splines, one family per input (former heterogeneous MinimalSplineKAN)")
def _minimal_kan_mixed(widths: Sequence[int], families: Sequence[str] = ("T", "ET"), n: int = 8,
                       shapes: Optional[Sequence[Optional[Dict[str, float]]]] = None,
                       a: float = -1.0, b: float = 1.0) -> torch.nn.Module:
    from minimal_kan import nn as N
    shapes = list(shapes) if shapes else [None] * len(families)
    specs = [N.EdgeSpec(generating_for(f, **(s or {})), n=int(n), a=a, b=b)
             for f, s in zip(families, shapes)]
    if len(specs) != int(widths[0]) or len(widths) != 2:
        raise ValueError("minimal-kan-mixed: one family per input of a one-layer network")
    return N.KAN([int(w) for w in widths], [specs])


@register("method", "tml-lsq", doc="[synthetic-jobs] label of deterministic least-squares records")
def _tml_lsq(widths: Sequence[int], **_: Any) -> torch.nn.Module:
    raise ValueError("tml-lsq labels least-squares records; it builds no model")


def n_coef_per_edge(variant: str, n: int) -> int:
    return n + 3 if variant == "cubicB" else n + 2


def lam_h(family: str, n: int, shape: Optional[Dict[str, float]] = None,
          a: float = -1.0, b: float = 1.0) -> float:
    """max |lambda| h of the configuration (area condition |lambda| h <= 2)."""
    if family == "B":
        return 0.0
    s = dict(REFERENCE[family])
    s.update(shape or {})
    h = (b - a) / n
    lam = {"T": s.get("gamma", 0.0), "H": s.get("kappa", 0.0),
           "EP": max(abs(s.get("p", 0.0)), abs(s.get("q", 0.0))),
           "ET": math.hypot(s.get("mu", 0.0), s.get("gamma", 0.0))}[family]
    return lam * h


def rmse(model, x, y) -> float:
    with torch.no_grad():
        return float(torch.sqrt(((model(x).squeeze(-1) - y) ** 2).mean()))


def edge_features(model, t):
    """(T, m) design matrix of the first-layer basis (one-edge networks and shared bases)."""
    lay = model.layers[0]
    if getattr(lay, "bases", None) is not None:      # minimal-spline KANLayer (EdgeKANLayer: bases None)
        return lay.bases[0].eval(t)
    return lay.features(t[:, None])[:, 0, :]


def set_first_coef(model, coef) -> None:
    """Coefficients (n_out, n_in, m) of the first layer (former ``layers[0].coef.copy_``)."""
    lay = model.layers[0]
    with torch.no_grad():
        if getattr(lay, "bases", None) is not None:
            for (q, p), (g, r) in edge_slots(lay):
                lay.params[g][r].copy_(coef[q, p, :lay.params[g].shape[1]])
        else:
            lay.coef.copy_(coef)


def lsq_one_layer(model, x, y):
    """Least squares of an L = 1 network [d, 1] (gelsd, minimal norm); sets the coefficients."""
    d = x.shape[1]
    cols = [edge_features(model, x[:, p]) for p in range(d)]
    A = torch.cat(cols, dim=1)
    sol = torch.linalg.lstsq(A, y[:, None], driver="gelsd").solution[:, 0]
    set_first_coef(model, sol.reshape(1, d, cols[0].shape[1]))
    return sol


def train_tol(model, data, seed: int, cap: int = 20000, extend_to: Optional[int] = None,
              check_every: int = 50, tols: Sequence[float] = (1e-12,),
              stop_tol: Optional[float] = 1e-12, metric: str = "test",
              legacy_stop_on_test: bool = False) -> Dict[str, Any]:
    """Training to a tolerance on ``training.train``.

    ``metric="test"`` (stop and epochs_to on TEST rmse) is accepted only with
    ``legacy_stop_on_test=True``: reproduction of the published T-ML-8 runs."""
    rec = train(model, data_dict(data), seed=seed, init="generator", lr=1e-2, steps=cap,
                extend_to=extend_to, check_every=check_every, tols=tols, stop_metric=metric,
                stop_tol=stop_tol, legacy_stop_on_test=legacy_stop_on_test)
    out = {k: rec[k] for k in ("seed", "epochs_to", "epochs_to_ext", "stopped_at", "cap", "extend_to",
                               "diverged", "seconds", "report_point", "best_epoch", "rmse_test",
                               "rmse_train", "rmse_test_final", "rmse_train_final", "best_upto")}
    out["rmse_test_at_cap"] = rec["rmse_stop_at_cap"]
    out["curve"] = [list(c) for c in rec["curve"]]
    return out


def jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=float))


# =================================================================================================
#  T-ML-8 (former experiments/paper-ml/T-ML-8/run_tml8_ep_et.py, protocol r3)
# =================================================================================================
TML8_S_STAR = {"EP": {"p": 1.0, "q": 3.0}, "ET": {"mu": 1.0, "gamma": 1.4}}
TML8_OWN = {"EP": "f_EP", "ET": "f_ET"}
TML8_DELTAS = (-0.10, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.10)
TML8_N_K1 = (5, 10, 20, 40)
TML8_N_K3 = (5, 10, 20, 40, 80)
TML8_CAP, TML8_EXT = 20000, 40000


def _dname(fam: str, d: float) -> str:
    return f"f_{fam}{d:+.2f}"


def tml8_lsq_err(tgt, variant, n, shape=None) -> float:
    m = model_for(variant, [1, 1], n, shape)
    x_tr, y_tr, x_te, y_te = data_tuple(tgt)
    lsq_one_layer(m, x_tr, y_tr)
    return rmse(m, x_te, y_te)


def _slope(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def tml8_lsq_part(fams=("EP", "ET")) -> Dict[str, Any]:
    """Deterministic least-squares part (K1, K2, K3, window G, references T / H)."""
    S, D = TML8_S_STAR, TML8_DELTAS
    out: Dict[str, Any] = {"K1": {}, "K2": {}, "K3": {}, "G": {}, "ref_TH": {}}
    for fam in fams:
        f = target(TML8_OWN[fam])
        out["K1"][fam] = {n: tml8_lsq_err(f, fam, n, S[fam]) for n in TML8_N_K1}
        e_d = {d: tml8_lsq_err(target(_dname(fam, d)), fam, 20, S[fam]) for d in D}
        pos, neg = [d for d in D if d > 0], [d for d in D if d < 0]
        f5 = target(_dname(fam, 0.05))
        e_h = {n: tml8_lsq_err(f5, fam, n, S[fam]) for n in (10, 20, 40)}
        out["K2"][fam] = {"E_delta_n20": e_d,
                          "slope_delta_pos": _slope(pos, [e_d[d] for d in pos]),
                          "slope_delta_neg": _slope([-d for d in neg], [e_d[d] for d in neg]),
                          "E_n_delta+0.05": e_h,
                          "order_h": _slope([2.0 / n for n in (10, 20, 40)], [e_h[n] for n in (10, 20, 40)])}
        out["K3"][fam] = {v: {n: tml8_lsq_err(f, v, n, sh) for n in TML8_N_K3}
                          for v, sh in ((fam, S[fam]), ("B", None), ("cheb", None))}
        out["G"][fam] = {d: {n: tml8_lsq_err(target(_dname(fam, d)), "B", n)
                             / max(tml8_lsq_err(target(_dname(fam, d)), fam, n, S[fam]), 1e-300)
                             for n in (10, 20, 40)} for d in D}
    for fam, key in (("T", "gamma"), ("H", "kappa")):
        tg = (lambda d: target(f"f_T{d:+.2f}")) if fam == "T" else (lambda d: target(_dname("H", d)))
        e_h = {n: tml8_lsq_err(tg(0.05), fam, n, {key: 3.0}) for n in (10, 20, 40)}
        e_d = {d: tml8_lsq_err(tg(d), fam, 20, {key: 3.0}) for d in D if d > 0}
        out["ref_TH"][fam] = {"E_n_delta+0.05": e_h,
                              "order_h": _slope([2.0 / n for n in (10, 20, 40)], [e_h[n] for n in (10, 20, 40)]),
                              "slope_delta_pos": _slope(list(e_d), list(e_d.values()))}
    return out


def tml8_lsq_controls(fams=("EP", "ET")) -> Dict[str, Any]:
    S, D = TML8_S_STAR, TML8_DELTAS
    out: Dict[str, Any] = {"K2_cheb": {}, "G_cheb": {}, "ctrl": {}}
    for fam in fams:
        out["K2_cheb"][fam] = {d: tml8_lsq_err(target(_dname(fam, d)), "cheb", 20) for d in D}
        out["G_cheb"][fam] = {d: {n: tml8_lsq_err(target(_dname(fam, d)), "cheb", n)
                                  / max(tml8_lsq_err(target(_dname(fam, d)), fam, n, S[fam]), 1e-300)
                                  for n in (10, 20, 40)} for d in D}
    for tg in ("runge", "mixed"):
        f = target(tg)
        out["ctrl"][tg] = {v: {n: tml8_lsq_err(f, v, n, S.get(v)) for n in TML8_N_K3}
                           for v in ("EP", "ET", "B", "cheb")}
    return out


def tml8_target_of(job):
    if job.get("delta") is not None:
        return target(_dname(job["fam"], job["delta"]))
    return target(job["target"])


def tml8_worker(job, legacy_stop_on_test: bool) -> Dict[str, Any]:
    """One training job; kinds K1, K2, K3, CTRL (RQ1), RQ3, RQ4, RQ2 (two-stage).  Stop at TEST
    RMSE <= 1e-12 as in the published run (``legacy_stop_on_test``)."""
    if job["kind"] == "RQ2":
        return tml8_rq2(job, legacy_stop_on_test)
    tgt = tml8_target_of(job)
    data = data_tuple(tgt)
    model = model_for(job["variant"], [tgt.d, 1], job["n"], job.get("shape"))
    ext = TML8_EXT if job["seed"] in (1, 2) else None
    r = train_tol(model, data, job["seed"], cap=TML8_CAP, extend_to=ext, tols=(1e-4, 1e-6, 1e-12),
                  stop_tol=1e-12, legacy_stop_on_test=legacy_stop_on_test)
    r["n_coef_edge"] = n_coef_per_edge(job["variant"] if job["variant"] != "TET" else "B", job["n"])
    return r


def tml8_rq2(job, legacy_stop_on_test: bool) -> Dict[str, Any]:
    """Two-stage estimate: LSQ per grid candidate, selection on 200 of 1000 training points, then Adam."""
    fam, n = job["fam"], 20
    x_tr, y_tr, x_te, y_te = data_tuple(tml8_target_of(job))
    g = torch.Generator().manual_seed(1000 + job["seed"])
    perm = torch.randperm(x_tr.shape[0], generator=g)
    iv, it = perm[:200], perm[200:]
    if fam == "EP":
        ps = [0.25 * (16.0 ** (i / 15)) for i in range(16)]
        qs = [0.5 * (16.0 ** (i / 15)) for i in range(16)]
        cands = [{"p": p, "q": q} for p in ps for q in qs if p < q and q / p >= 1.2]
    else:
        mus = [0.1 + i * (2.9 / 15) for i in range(16)]
        gs = [0.1 + i * (1.45 / 15) for i in range(16)]
        cands = [{"mu": m, "gamma": gg} for m in mus for gg in gs]
    best, best_v = None, float("inf")
    for c in cands:
        if lam_h(fam, n, c) > 2.0:
            continue
        m = model_for(fam, [1, 1], n, c)
        lsq_one_layer(m, x_tr[it], y_tr[it])
        v = rmse(m, x_tr[iv], y_tr[iv])
        if v < best_v:
            best, best_v = c, v
    data = (x_tr, y_tr, x_te, y_te)
    kw = dict(cap=TML8_CAP, tols=(1e-12,), stop_tol=1e-12, legacy_stop_on_test=legacy_stop_on_test)
    r = train_tol(model_for(fam, [1, 1], n, best), data, job["seed"], **kw)
    rb = train_tol(model_for("B", [1, 1], n), data, job["seed"], **kw)
    true = {k: v * (1.0 + (job["delta"] or 0.0)) for k, v in TML8_S_STAR[fam].items()}
    return {"selected": best, "true": true, "n_cand": len(cands), "val_rmse": best_v,
            "rmse_test": r["rmse_test"], "rmse_test_B": rb["rmse_test"],
            "G": rb["rmse_test"] / max(r["rmse_test"], 1e-300), "seconds": r["seconds"] + rb["seconds"]}


def tml8_plan(mode: str = "full") -> List[Dict[str, Any]]:
    """Plan of the full T-ML-8 run (490 jobs)."""
    jobs: List[Dict[str, Any]] = []
    S, fams, seeds = TML8_S_STAR, ("EP", "ET"), (1, 2, 3, 4, 5)
    for fam in fams:
        tg = TML8_OWN[fam]
        for s in seeds:
            for n in TML8_N_K1:
                jobs.append(dict(kind="K1", fam=fam, target=tg, variant=fam, shape=S[fam], n=n, seed=s))
            for d in TML8_DELTAS:
                jobs.append(dict(kind="K2", fam=fam, target=tg, variant=fam, shape=S[fam], n=20, seed=s, delta=d))
            for v in (fam, "B", "cheb"):
                for n in TML8_N_K3:
                    jobs.append(dict(kind="K3", fam=fam, target=tg, variant=v,
                                     shape=S[fam] if v == fam else None, n=n, seed=s))
            for d in (0.0, 0.05, -0.05):
                jobs.append(dict(kind="RQ2", fam=fam, target=tg, variant=fam, seed=s, delta=d))
        for tg2 in ("sep2d_et", "comp2d_et"):
            for v in VARIANTS:
                for s in seeds:
                    jobs.append(dict(kind="RQ3", fam=fam, target=tg2, variant=v, n=10, seed=s,
                                     shape=S[v] if v in S else None))
    for v in ("TET", "T", "ET", "B", "EP", "H"):
        for n in TML8_N_K1:
            for s in seeds:
                jobs.append(dict(kind="RQ4", fam="ET", target="add2d_tet", variant=v, n=n, seed=s,
                                 shape=S.get(v)))
    seen, uniq = set(), []
    for j in jobs:
        key = (j["kind"], j["target"], j["variant"], j.get("n", 20), j["seed"], j.get("delta"),
               j["fam"] if j["kind"] != "RQ3" else "")
        if key in seen:
            continue
        seen.add(key)
        j["id"] = "|".join(str(x) for x in key)
        uniq.append(j)
    return uniq


def tml8_plan_controls() -> List[Dict[str, Any]]:
    """Plan of the T-ML-8 controls (280 jobs, validation V10)."""
    jobs = []
    for fam in ("EP", "ET"):
        for s in (1, 2, 3, 4, 5):
            for d in TML8_DELTAS:
                jobs.append(dict(kind="K2", fam=fam, target=TML8_OWN[fam], variant="cheb", shape=None,
                                 n=20, seed=s, delta=d))
    for tg in ("runge", "mixed"):
        for v in ("EP", "ET", "B", "cheb"):
            for n in TML8_N_K3:
                for s in (1, 2, 3, 4, 5):
                    jobs.append(dict(kind="CTRL", fam=v if v in TML8_S_STAR else "ET", target=tg, variant=v,
                                     shape=TML8_S_STAR.get(v), n=n, seed=s))
    for j in jobs:
        j["id"] = "|".join(str(x) for x in (j["kind"], j["target"], j["variant"], j["n"], j["seed"],
                                            j.get("delta"), j["fam"]))
    return jobs


# =================================================================================================
#  Job protocols of the task ``synthetic-jobs``: plan -> nodes, run(node), legacy records
# =================================================================================================
class Protocol:
    """A former protocol script: ``nodes(tp)`` lists the jobs; ``run(node, tp)`` -> result dict;
    ``legacy(tp, root)`` -> [(node, result)] read from the stored raw files of the published run.
    A node is {batch, id, job, variant, target, seed}; batch = former raw file of the job."""
    name = ""

    def nodes(self, tp: Dict[str, Any]) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def run(self, node: Dict[str, Any], tp: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def legacy(self, tp: Dict[str, Any], root: str) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        return []


PROTOCOLS: Dict[str, Protocol] = {}


def protocol(cls):
    PROTOCOLS[cls.name] = cls()
    return cls


def _node(batch, job, variant=None, target_=None, seed=None, nid=None):
    return {"batch": batch, "id": nid if nid is not None else job["id"], "job": job,
            "variant": variant if variant is not None else job["variant"],
            "target": target_ if target_ is not None else job["target"],
            "seed": int(seed if seed is not None else job["seed"])}


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _path(root: str, p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(root, p)


@protocol
class TML8(Protocol):
    """T-ML-8 r3: full run (490 jobs) + its least-squares part, declared controls (280) + their LSQ."""
    name = "tml8"
    BATCHES = ("full", "controls")

    def nodes(self, tp):
        out = [_node("full", j) for j in tml8_plan("full")]
        out.append(_node("full-lsq", {"part": "lsq", "fams": ["EP", "ET"]}, "lsq", "-", 0, "lsq"))
        out += [_node("controls", j) for j in tml8_plan_controls()]
        out.append(_node("controls-lsq", {"part": "lsq-controls", "fams": ["EP", "ET"]}, "lsq", "-", 0,
                         "lsq-controls"))
        return out

    def run(self, node, tp):
        legacy_test = bool(tp.get("legacy_stop_on_test", False))
        part = node["job"].get("part")
        if part == "lsq":
            return tml8_lsq_part(tuple(node["job"]["fams"]))
        if part == "lsq-controls":
            return tml8_lsq_controls(tuple(node["job"]["fams"]))
        return tml8_worker(node["job"], legacy_test)

    def legacy(self, tp, root):
        raw = tp.get("legacy_raw") or {}
        out = []
        for batch in self.BATCHES:
            if batch in raw:
                for row in _read_jsonl(_path(root, raw[batch])):
                    out.append((_node(batch, row["job"]), row.get("result") or {}))
            lk = f"{batch}-lsq"
            if lk in raw:
                with open(_path(root, raw[lk]), encoding="utf-8") as fh:
                    lsq = json.load(fh)["lsq"]
                nid = "lsq" if batch == "full" else "lsq-controls"
                out.append((_node(lk, {"part": nid, "fams": ["EP", "ET"]}, "lsq", "-", 0, nid), lsq))
        return out


# =================================================================================================
#  Task
# =================================================================================================
@register("task", "synthetic-jobs",
          doc="job plan of a former synthetic protocol (T-ML-3/-6/-8); one record per job, legacy raw read")
class SyntheticJobsTask(Task):
    """task_params: protocol (tml8 | tml6 | tml3), legacy_raw {batch: path}, legacy_stop_on_test,
    batches (optional subset of batches to plan), threads (default 1)."""
    name = "synthetic-jobs"
    needs_budget = False
    resample_ignore = (r"^seconds_adam$", r"^wall$")

    def __init__(self, config) -> None:
        super().__init__(config)
        tp = config.task_params
        if tp.get("protocol") not in PROTOCOLS:
            raise ValueError(f"task_params.protocol must be one of {sorted(PROTOCOLS)}")
        self.proto = PROTOCOLS[tp["protocol"]]
        if tp.get("legacy_stop_on_test") and not config.stop.legacy_stop_on_test:
            raise ValueError("task_params.legacy_stop_on_test needs stop.legacy_stop_on_test: true")
        self._nodes: Optional[List[Dict[str, Any]]] = None

    def nodes(self) -> List[Dict[str, Any]]:
        if self._nodes is None:
            keep = self.config.task_params.get("batches")
            self._nodes = [n for n in self.proto.nodes(self.config.task_params)
                           if keep is None or n["batch"] in keep]
        return self._nodes

    @staticmethod
    def cell_of(node: Dict[str, Any]) -> Cell:
        return Cell(node["variant"], node["target"], (("job", f"{node['batch']}:{node['id']}"),))

    def cells(self) -> List[Cell]:
        return [self.cell_of(n) for n in self.nodes()]

    def jobs(self):
        from ...common.layout import filter_seeds
        yield from filter_seeds(self.config, [(self.cell_of(n), n["seed"]) for n in self.nodes()])

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def _node_of(self, cell: Cell) -> Dict[str, Any]:
        if not hasattr(self, "_by_key"):
            self._by_key = {self.cell_of(n).key: n for n in self.nodes()}
        return self._by_key[cell.key]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        torch.set_num_threads(int(self.config.task_params.get("threads", 1)))
        node = self._node_of(cell)
        res = jsonable(self.proto.run(node, self.config.task_params))
        return {"node": jsonable(node), "metrics": res, "timing": {"seconds": res.get("seconds")}}

    def stored_records(self) -> List[Dict[str, Any]]:
        out = []
        for node, res in self.proto.legacy(self.config.task_params, self.config.root or os.getcwd()):
            c = self.cell_of(node)
            out.append({"experiment": self.config.name, "cell": c.key, "factors": dict(c.factors),
                        "seed": node["seed"], "step": 0, "method": node["variant"],
                        "target": node["target"], "status": "ok", "node": node, "metrics": res,
                        "timing": {"seconds": res.get("seconds") if isinstance(res, dict) else None}})
        return out

    def resample_summary(self, pairs):
        """Reported-point RMSE / e' relative differences and equality of the verdict-relevant flags."""
        n, mx, same = 0, 0.0, 0
        for old, new in pairs:
            n += 1
            o, f = old["metrics"], new["metrics"]
            for k in ("rmse_test", "rmse_train", "e_prime", "G"):
                if isinstance(o.get(k), (int, float)) and isinstance(f.get(k), (int, float)):
                    a, b = float(o[k]), float(f[k])
                    if a != b:
                        mx = max(mx, abs(a - b) / max(abs(a), abs(b), 1e-300))
            same += all(o.get(k) == f.get(k) for k in ("learned", "diverged", "selected", "stopped_at")
                        if k in o)
        return {"jobs": n, "max_rel_diff_reported_metrics": mx, "same_flags": same}


def records_by_batch(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Raw rows {id, job, result, error} grouped by batch, in the order of the records."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        if r.get("status") != "ok" or "node" not in r:
            continue
        nd = r["node"]
        out.setdefault(nd["batch"], []).append({"id": nd["id"], "job": nd["job"], "result": r["metrics"],
                                                "error": None})
    return out


from . import analysis as _analysis  # noqa: E402,F401  (registers the analysis kinds)
from . import tml6 as _tml6  # noqa: E402,F401  (registers the protocol tml6)
from . import tml3 as _tml3  # noqa: E402,F401  (registers the protocol tml3 and the analysis kind tml3-ladder)
from . import tml3_rest as _tml3_rest  # noqa: E402,F401  (registers the analysis kind tml3-admission-rest)
