#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-ML-8 (protocol r3): transfer of RQ1-RQ5 to EP and ET.

Usage:
  python run_tml8_ep_et.py --mode pilot   # protocol pilot: f_ET x seeds 1-2, RQ1
  python run_tml8_ep_et.py --mode plan    # print the full job plan (counts), run nothing
  python run_tml8_ep_et.py --mode full    # full run (started by the supervisor only)
  python run_tml8_ep_et.py --mode smoke   # one job of every RQ2-RQ4 kind (timing for the budget)

Raw output: experiments/grant_kan/T-ML-8/raw/<mode>.jsonl (one JSON line per job)
and <mode>-lsq.json (deterministic least-squares part, replicate_kind none).
EP: s = (p, q) -> BasisConfig('EP', l1=-q, l2=-p); ET: s = (mu, gamma).
Two-parameter detuning: s = (1 + delta) s*.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "common"))

import torch  # noqa: E402

import gk_harness as H  # noqa: E402
import gk_targets as T  # noqa: E402
from gk_runner import run_jobs  # noqa: E402

S_STAR = {"EP": {"p": 1.0, "q": 3.0}, "ET": {"mu": 1.0, "gamma": 1.4}}
OWN_TARGET = {"EP": "f_EP", "ET": "f_ET"}
DELTAS = (-0.10, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.10)
N_K1 = (5, 10, 20, 40)
N_K3 = (5, 10, 20, 40, 80)
CAP, EXT = 20000, 40000


def scaled(fam, delta):
    return {k: v * (1.0 + delta) for k, v in S_STAR[fam].items()}


def detuned_target(fam, delta):
    """f_s for s = (1 + delta) s*: same functional form as f_EP / f_ET with scaled roots."""
    if fam == "ET":
        mu, g = 1.0 * (1 + delta), 1.4 * (1 + delta)
        return T.Target(f"f_ET{delta:+.2f}", 1, lambda t: torch.exp(-mu * t) * torch.sin(g * t + 0.4),
                        formula=f"e^(-{mu:g}t) sin({g:g}t + 0.4)")
    p, q = 1.0 * (1 + delta), 3.0 * (1 + delta)
    return T.Target(f"f_EP{delta:+.2f}", 1,
                    lambda t: 0.3 + torch.exp(-p * t) - 0.6 * torch.exp(-q * t),
                    formula=f"0.3 + e^(-{p:g}t) - 0.6 e^(-{q:g}t)")


# --------------------------------------------------------------------------
#  Deterministic least-squares part (RQ1: K1, K2, K3 and window G(delta); RQ5 cond)
# --------------------------------------------------------------------------

def lsq_err(target, variant, n, shape=None):
    m = H.build_model(variant, [1, 1], n, shape)
    x_tr, y_tr, x_te, y_te = H.make_data(target)
    H.lsq_one_layer(m, x_tr, y_tr)
    return H._rmse(m, x_te, y_te)


def slope(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def lsq_part(fams):
    """Detuning convention (same as the training jobs): the TARGET is detuned,
    f_s with s = (1 + delta) s*, the space is kept at s*."""
    out = {"K1": {}, "K2": {}, "K3": {}, "G": {}, "ref_TH": {}}
    for fam in fams:
        f = T.get_target(OWN_TARGET[fam])
        out["K1"][fam] = {n: lsq_err(f, fam, n, S_STAR[fam]) for n in N_K1}
        e_d = {d: lsq_err(detuned_target(fam, d), fam, 20, S_STAR[fam]) for d in DELTAS}
        pos = [d for d in DELTAS if d > 0]
        neg = [d for d in DELTAS if d < 0]
        f5 = detuned_target(fam, 0.05)
        e_h = {n: lsq_err(f5, fam, n, S_STAR[fam]) for n in (10, 20, 40)}
        out["K2"][fam] = {"E_delta_n20": e_d,
                          "slope_delta_pos": slope(pos, [e_d[d] for d in pos]),
                          "slope_delta_neg": slope([-d for d in neg], [e_d[d] for d in neg]),
                          "E_n_delta+0.05": e_h,
                          "order_h": slope([2.0 / n for n in (10, 20, 40)],
                                           [e_h[n] for n in (10, 20, 40)])}
        k3 = {}
        for v, sh in [(fam, S_STAR[fam]), ("B", None), ("cheb", None)]:
            k3[v] = {n: lsq_err(f, v, n, sh) for n in N_K3}
        out["K3"][fam] = k3
        out["G"][fam] = {d: {n: lsq_err(detuned_target(fam, d), "B", n)
                             / max(lsq_err(detuned_target(fam, d), fam, n, S_STAR[fam]), 1e-300)
                             for n in (10, 20, 40)} for d in DELTAS}
    for fam, key in (("T", "gamma"), ("H", "kappa")):
        def tg(d):
            w = 3.0 * (1 + d)
            if fam == "T":
                return T.Target(f"f_T{d:+.2f}", 1, lambda t: torch.sin(w * t + 0.4))
            return T.Target(f"f_H{d:+.2f}", 1, lambda t: torch.sinh(w * t))
        e_h = {n: lsq_err(tg(0.05), fam, n, {key: 3.0}) for n in (10, 20, 40)}
        e_d = {d: lsq_err(tg(d), fam, 20, {key: 3.0}) for d in DELTAS if d > 0}
        out["ref_TH"][fam] = {"E_n_delta+0.05": e_h,
                              "order_h": slope([2.0 / n for n in (10, 20, 40)], [e_h[n] for n in (10, 20, 40)]),
                              "slope_delta_pos": slope(list(e_d), list(e_d.values()))}
    return out


# --------------------------------------------------------------------------
#  Training jobs
# --------------------------------------------------------------------------

def target_of(job):
    if job.get("delta") is not None:
        return detuned_target(job["fam"], job["delta"])
    return T.get_target(job["target"])


def worker(job):
    """One training run; kinds: K1, K2, K3 (RQ1), RQ3, RQ4, RQ2 (two-stage)."""
    kind = job["kind"]
    if kind == "RQ2":
        return rq2_two_stage(job)
    tgt = target_of(job)
    data = H.make_data(tgt)
    widths = [tgt.d, 1]
    if kind == "RQ4" and job["variant"] == "TET":
        from minimal_kan.core.kan_model import MinimalSplineKAN
        cfgs = [[H.basis_config("T", job["n"], {"gamma": 3.0}),
                 H.basis_config("ET", job["n"], S_STAR["ET"])]]
        model = MinimalSplineKAN(widths, cfgs, use_base=False)
    else:
        model = H.build_model(job["variant"], widths, job["n"], job.get("shape"))
    ext = EXT if job["seed"] in (1, 2) else None
    r = H.train_tol(model, data, job["seed"], cap=CAP, extend_to=ext,
                    tols=(1e-4, 1e-6, 1e-12), stop_tol=1e-12)
    r["n_coef_edge"] = H.n_coef_per_edge(job["variant"] if job["variant"] != "TET" else "B", job["n"])
    return r


def rq2_two_stage(job):
    """Two-stage estimate (RQ2): LSQ on each grid candidate, select by validation
    (200 of 1000 training points), then fine-tune coefficients by Adam at the
    selected s.  Grid: EP p in [0.25, 4], q in [0.5, 8] log-spaced, p < q;
    ET mu in [0.1, 3] x gamma in [0.1, 1.55] uniform; 16 x 16; n = 20."""
    fam, n = job["fam"], 20
    tgt = target_of(job)
    x_tr, y_tr, x_te, y_te = H.make_data(tgt)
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
        if H.lam_h(fam, n, c) > 2.0:
            continue
        m = H.build_model(fam, [1, 1], n, c)
        H.lsq_one_layer(m, x_tr[it], y_tr[it])
        v = H._rmse(m, x_tr[iv], y_tr[iv])
        if v < best_v:
            best, best_v = c, v
    m = H.build_model(fam, [1, 1], n, best)
    r = H.train_tol(m, (x_tr, y_tr, x_te, y_te), job["seed"], cap=CAP, tols=(1e-12,), stop_tol=1e-12)
    mb = H.build_model("B", [1, 1], n)
    rb = H.train_tol(mb, (x_tr, y_tr, x_te, y_te), job["seed"], cap=CAP, tols=(1e-12,), stop_tol=1e-12)
    true = scaled(fam, job["delta"] or 0.0)
    return {"selected": best, "true": true, "n_cand": len(cands), "val_rmse": best_v,
            "rmse_test": r["rmse_test"], "rmse_test_B": rb["rmse_test"],
            "G": rb["rmse_test"] / max(r["rmse_test"], 1e-300), "seconds": r["seconds"] + rb["seconds"]}


def plan(mode):
    jobs = []
    fams = ("ET",) if mode == "pilot" else ("EP", "ET")
    seeds = (1, 2) if mode == "pilot" else (1, 2, 3, 4, 5)
    for fam in fams:
        tg = OWN_TARGET[fam]
        for s in seeds:
            for n in N_K1:
                jobs.append(dict(kind="K1", fam=fam, target=tg, variant=fam, shape=S_STAR[fam], n=n, seed=s))
            for d in DELTAS:
                jobs.append(dict(kind="K2", fam=fam, target=tg, variant=fam, shape=S_STAR[fam], n=20,
                                 seed=s, delta=d))
            for v in (fam, "B", "cheb"):
                for n in N_K3:
                    jobs.append(dict(kind="K3", fam=fam, target=tg, variant=v,
                                     shape=S_STAR[fam] if v == fam else None, n=n, seed=s))
            if mode in ("full", "smoke"):
                for d in (0.0, 0.05, -0.05):
                    jobs.append(dict(kind="RQ2", fam=fam, target=tg, variant=fam, seed=s, delta=d))
        if mode in ("full", "smoke"):
            for tg2 in ("sep2d_et", "comp2d_et"):
                for v in H.VARIANTS:
                    for s in seeds:
                        jobs.append(dict(kind="RQ3", fam=fam, target=tg2, variant=v, n=10, seed=s,
                                         shape=S_STAR[v] if v in S_STAR else None))
    if mode in ("full", "smoke"):
        for v in ("TET", "T", "ET", "B", "EP", "H"):
            for n in N_K1:
                for s in seeds:
                    jobs.append(dict(kind="RQ4", fam="ET", target="add2d_tet", variant=v, n=n, seed=s,
                                     shape=S_STAR.get(v)))
    # RQ3 jobs were generated once per fam; keep one copy
    seen, uniq = set(), []
    for j in jobs:
        key = (j["kind"], j["target"], j["variant"], j.get("n", 20), j["seed"], j.get("delta"), j["fam"] if j["kind"] != "RQ3" else "")
        if key in seen:
            continue
        seen.add(key)
        j["id"] = "|".join(str(x) for x in key)
        uniq.append(j)
    if mode == "smoke":
        kinds, pick = set(), []
        for j in uniq:
            if j["kind"] in ("RQ2", "RQ3", "RQ4") and (j["kind"], j["variant"] == "TET") not in kinds:
                kinds.add((j["kind"], j["variant"] == "TET"))
                pick.append(j)
        return pick
    return uniq


# --------------------------------------------------------------------------
#  Declared controls not run in the full run (validation V10, 2026-10-21):
#  runge / mixed targets and Chebyshev on ALL RQ1 targets (incl. detuned K2/G).
#  Same procedure and seeds as the full run; output raw/controls*.json(l).
# --------------------------------------------------------------------------
CONTROL_TARGETS = ("runge", "mixed")


def lsq_controls(fams):
    out = {"K2_cheb": {}, "G_cheb": {}, "ctrl": {}}
    for fam in fams:
        out["K2_cheb"][fam] = {d: lsq_err(detuned_target(fam, d), "cheb", 20) for d in DELTAS}
        out["G_cheb"][fam] = {d: {n: lsq_err(detuned_target(fam, d), "cheb", n)
                                  / max(lsq_err(detuned_target(fam, d), fam, n, S_STAR[fam]), 1e-300)
                                  for n in (10, 20, 40)} for d in DELTAS}
    for tg in CONTROL_TARGETS:
        f = T.get_target(tg)
        out["ctrl"][tg] = {v: {n: lsq_err(f, v, n, S_STAR.get(v)) for n in N_K3}
                           for v in ("EP", "ET", "B", "cheb")}
    return out


def plan_controls():
    jobs = []
    for fam in ("EP", "ET"):
        for s in (1, 2, 3, 4, 5):
            for d in DELTAS:
                jobs.append(dict(kind="K2", fam=fam, target=OWN_TARGET[fam], variant="cheb", shape=None,
                                 n=20, seed=s, delta=d))
    for tg in CONTROL_TARGETS:
        for v in ("EP", "ET", "B", "cheb"):
            for n in N_K3:
                for s in (1, 2, 3, 4, 5):
                    jobs.append(dict(kind="CTRL", fam=v if v in S_STAR else "ET", target=tg, variant=v,
                                     shape=S_STAR.get(v), n=n, seed=s))
    for j in jobs:
        j["id"] = "|".join(str(x) for x in (j["kind"], j["target"], j["variant"], j["n"], j["seed"],
                                            j.get("delta"), j["fam"]))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "full", "plan", "smoke", "lsq-only", "controls"), required=True)
    ap.add_argument("--nproc", type=int, default=4)
    a = ap.parse_args()
    raw = os.path.join(_HERE, "raw")
    if a.mode == "plan":
        from collections import Counter
        jobs = plan("full")
        print(len(jobs), Counter(j["kind"] for j in jobs))
        return
    if a.mode == "controls":
        torch.set_num_threads(1)
        prov = H.provenance()
        jobs = plan_controls()
        H.write_json(os.path.join(raw, "controls-meta.json"),
                     {"protocol": "T-ML-8 r3 (declared controls, validation V10)", "mode": a.mode,
                      "provenance": prov, "n_jobs": len(jobs), "cap": CAP, "extend_to_seeds_1_2": EXT,
                      "s_star": S_STAR})
        H.write_json(os.path.join(raw, "controls-lsq.json"),
                     {"provenance": prov, "lsq": lsq_controls(("EP", "ET"))})
        run_jobs(jobs, worker, os.path.join(raw, "controls.jsonl"), a.nproc)
        return
    jobs = plan(a.mode)
    prov = H.provenance()
    H.write_json(os.path.join(raw, f"{a.mode}-meta.json"),
                 {"protocol": "T-ML-8 r3", "mode": a.mode, "provenance": prov, "n_jobs": len(jobs),
                  "cap": CAP, "extend_to_seeds_1_2": EXT, "s_star": S_STAR})
    if a.mode == "lsq-only":
        torch.set_num_threads(1)
        H.write_json(os.path.join(raw, "pilot-lsq.json"),
                     {"provenance": prov, "lsq": lsq_part(("ET",))})
        return
    if a.mode != "smoke":
        torch.set_num_threads(1)
        lsq = lsq_part(("ET",) if a.mode == "pilot" else ("EP", "ET"))
        H.write_json(os.path.join(raw, f"{a.mode}-lsq.json"), {"provenance": prov, "lsq": lsq})
    run_jobs(jobs, worker, os.path.join(raw, f"{a.mode}.jsonl"), a.nproc)


if __name__ == "__main__":
    main()
