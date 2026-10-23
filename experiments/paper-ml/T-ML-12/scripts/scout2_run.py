"""Scout-2 of T-ML-12 (NOT a protocol run, not used for claims).

Mechanism check fixed before counting (papers/grant-kan/paper-ml/results/scout2-T-ML-12-rule.md):
minimal-spline edges can beat global bases only when the global basis loses spectral convergence
(kinks) AND a non-polynomial component dominates (many periods / strong damping).

Usage: OMP_NUM_THREADS=1 PYTHONPATH=src python .../scout2_run.py <target_name>
       ... scout2_run.py --list          (print target names and chosen omegas)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sl

from minimal_kan.bench.grant_bench import edges12 as E

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "raw", "scout2")

KINKS = {1: [0.137], 3: [-0.583, 0.137, 0.611], 5: [-0.761, -0.374, 0.137, 0.452, 0.733]}
MU_DAMP = 1.7
PS = [9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537]
STOP_RMSE = 1e-6
N_TR, N_VA, N_TE = 6200, 2000, 5000
STAGE2_MULT = (0.9, 0.95, 1.05, 1.1)
GAMMA_GRID = [float(2 ** (k / 2)) for k in range(0, 13)]           # 1 .. 64, step sqrt 2
H_PS = (0.5, 1.0, 2.0, 3.0)
EP_PAIRS = ((-2.0, 1.5), (-1.0, 1.5), (-2.0, 1.0), (-1.0, 1.0), (1.0, 2.0), (-2.0, -1.0))
ET_MUS = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)
FOURIER_EXT = (4.0, 3.0)
FOURIER_PER = (2.0, 2.1, 2.2, 2.35, 2.5)
LAM_H_MAX = 2.0


def selection_lattice():
    """All frequencies the ms selection can reach (stage 1 and stage-2 multiples)."""
    g = set(GAMMA_GRID)
    for x in GAMMA_GRID:
        for m in STAGE2_MULT:
            g.add(x * m)
    return sorted(g)


def choose_omega(target_wl: float) -> float:
    """Omega near target_wl/2 at >= 5 % from the ms lattice and >= 0.1 from Fourier integers."""
    lat = selection_lattice()
    periods = FOURIER_EXT + FOURIER_PER
    for d in np.linspace(0.0, 0.6, 601):
        for sgn in (1, -1):
            w = target_wl / 2.0 * (1.0 + sgn * d)
            if min(abs(w - x) / x for x in lat) < 0.05:
                continue
            if min(abs(w * p / (2 * np.pi) - round(w * p / (2 * np.pi))) for p in periods) < 0.1:
                continue
            return float(round(w, 4))
    raise RuntimeError(target_wl)


def targets():
    out = {}
    for wl in (20, 50, 100):
        w = choose_omega(wl)
        for m in (1, 3, 5):
            for damp in (False, True):
                name = f"{'dosc' if damp else 'osc'}_W{wl}_m{m}"
                out[name] = dict(omega=w, m=m, mu=MU_DAMP if damp else 0.0, kinks=KINKS[m])
    return out


def raw_f(cfg, x):
    s = np.exp(-cfg["mu"] * x) * np.sin(cfg["omega"] * x + 0.3)
    k = sum(np.abs(x - xk) for xk in cfg["kinks"]) * (0.4 / cfg["m"])
    return s + k


def ms_stage1():
    c = [{"family": "B"}]
    c += [{"family": "T", "gamma": g} for g in GAMMA_GRID]
    c += [{"family": "H", "p": p} for p in H_PS]
    c += [{"family": "EP", "l1": a, "l2": b} for a, b in EP_PAIRS]
    c += [{"family": "ET", "mu": m, "gamma": g} for m in ET_MUS for g in GAMMA_GRID]
    return c


def lam_abs(sh):
    f = sh["family"]
    if f == "T":
        return sh["gamma"]
    if f == "H":
        return sh["p"]
    if f == "EP":
        return max(abs(sh["l1"]), abs(sh["l2"]))
    if f == "ET":
        return float(np.hypot(sh["mu"], sh["gamma"]))
    return 0.0


def admissible_ms(sh, K):
    h = 2.0 / (K - 2)
    if lam_abs(sh) * h > LAM_H_MAX:
        return False
    try:
        return E.ms_valid(E.spec("ms", K, **sh))
    except Exception:
        return False


def lsq(F, y):
    c = F.mean(axis=0)
    A = F - c
    ym = float(y.mean())
    coef = sl.lstsq(A, y - ym, lapack_driver="gelsy")[0]
    return coef, c, ym


def rmse(F, coef, c, ym, y):
    r = (F - c) @ coef + ym - y
    return float(np.sqrt(np.mean(r * r)))


def fit_select(kind, cands, K, xtr, ytr, xva, yva, xte, yte):
    best = None
    n = 0
    for sh in cands:
        if kind == "ms" and not admissible_ms(sh, K):
            continue
        try:
            s = E.spec(kind, K, **sh)
            Ftr = E.features(s, xtr)
        except Exception:
            continue
        coef, c, ym = lsq(Ftr, ytr)
        n += 1
        e = rmse(E.features(s, xva), coef, c, ym, yva)
        if np.isfinite(e) and (best is None or e < best[0]):
            best = (e, sh, s, coef, c, ym)
    if best is None:
        return None
    e, sh, s, coef, c, ym = best
    return dict(shape=sh, val=e, test=rmse(E.features(s, xte), coef, c, ym, yte), n_solves=n)


WARM_P = 385   # from this budget on, stage 1 is restricted to the neighbourhood of the previous choice


def ms_neighbourhood(sh):
    """Stage-1 candidates around a previous choice: B, the same family with the frequency
    x {1/sqrt2, 1, sqrt2} (and the neighbouring mu for ET). Fewer candidates than the full grid,
    so this can only handicap the selection; used to bound the cost at P >= WARM_P."""
    c = [{"family": "B"}]
    f = sh["family"]
    r = 2 ** 0.5
    if f == "T":
        c += [{"family": "T", "gamma": sh["gamma"] * k} for k in (1 / r, 1.0, r)]
    elif f == "ET":
        mus = sorted(ET_MUS, key=lambda m: abs(m - sh["mu"]))[:3]
        c += [{"family": "ET", "mu": m, "gamma": sh["gamma"] * k} for m in mus for k in (1 / r, 1.0, r)]
    elif f == "H":
        c += [{"family": "H", "p": p} for p in H_PS]
    elif f == "EP":
        c += [{"family": "EP", "l1": a, "l2": b} for a, b in EP_PAIRS]
    return c


def ms_two_stage(K, xtr, ytr, xva, yva, xte, yte, prev=None):
    cand1 = ms_stage1() if prev is None else ms_neighbourhood(prev)
    r1 = fit_select("ms", cand1, K, xtr, ytr, xva, yva, xte, yte)
    if r1 is None:
        return None
    sh = r1["shape"]
    st2 = [sh]
    if sh["family"] in ("T", "ET"):
        st2 += [{**sh, "gamma": sh["gamma"] * m} for m in STAGE2_MULT]
    elif sh["family"] == "H":
        st2 += [{**sh, "p": sh["p"] * m} for m in STAGE2_MULT]
    r2 = fit_select("ms", st2, K, xtr, ytr, xva, yva, xte, yte)
    r2["n_solves"] += r1["n_solves"]
    r2["stage1_shape"] = sh
    return r2


METHODS = {
    "ms": ("ms", None),
    "ms_B": ("ms", [{"family": "B"}]),
    "bspl3": ("bspl", [{"k": 3}]),
    "cheb": ("cheb", [{}]),
    "fourier_ext": ("fourier", [{"period": p} for p in FOURIER_EXT]),
    "fourier_per": ("fourier", [{"period": p} for p in FOURIER_PER]),
    "rbf": ("rbf", [{"width_ratio": w} for w in (0.5, 1.0, 2.0)]),
}


def run(name):
    cfg = targets()[name]
    xs = np.linspace(-1, 1, 200001)
    scale = float(np.max(np.abs(raw_f(cfg, xs))))
    rng = lambda s: np.random.default_rng(s).uniform(-1, 1, size={1: N_TR, 2: N_VA, 3: N_TE}[s])
    xtr, xva, xte = rng(1), rng(2), rng(3)
    ytr, yva, yte = (raw_f(cfg, x) / scale for x in (xtr, xva, xte))
    rows = []
    t0 = time.perf_counter()
    for m, (kind, cands) in METHODS.items():
        done = False
        for P in PS:
            if done:
                break
            K_max = P - 1 + (0 if kind == "rbf" else 1)
            K = E.feasible_K(kind, K_max)
            if K is None:
                rows.append(dict(method=m, P=P, status="infeasible"))
                continue
            t1 = time.perf_counter()
            if m == "ms":
                prev = None
                if P >= WARM_P:
                    okr = [x for x in rows if x["method"] == "ms" and x.get("status") == "ok"]
                    prev = okr[-1]["shape"] if okr else None
                r = ms_two_stage(K, xtr, ytr, xva, yva, xte, yte, prev)
            else:
                r = fit_select(kind, cands, K, xtr, ytr, xva, yva, xte, yte)
            if r is None:
                rows.append(dict(method=m, P=P, K=K, status="no admissible"))
                continue
            rows.append(dict(method=m, P=P, K=K, status="ok", sec=time.perf_counter() - t1, **r))
            if r["test"] <= STOP_RMSE:
                done = True
    out = dict(target=name, cfg=cfg, scale=scale, Ps=PS, rows=rows, wall_s=time.perf_counter() - t0)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(name, "done", round(out["wall_s"], 1), "s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--list":
        for k, v in targets().items():
            print(k, v)
    else:
        run(sys.argv[1])
