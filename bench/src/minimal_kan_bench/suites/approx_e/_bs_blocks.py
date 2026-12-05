"""Rows of the blocks of the former E15 (``run_e15_stability.py`` blocks 1-5 and the mpmath control,
``run_e15_scale.py`` blocks A-E) on ``_bs_measure``.  ``specs(block)`` lists the rows of a block (the former
loops, in their order); ``compute(block, spec, frame)`` computes one row in the shape of the former raw files.
Rows derived from other rows (``den_min_spread`` of scale_invariance, ``window_all_ok``) are built by the analysis.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import torch

from minimal_kan import basis as MB

from . import _bs_measure as M

NS = [5, 10, 20, 40, 80]
REF = 0.4                                     # former SHAPE_SCALE_REF
SCALES = [0.2, 0.4, 1.0, 2.0, 3.0, 4.0, 5.0]  # former run_e15_scale.SCALES
GRID_T = [0.01, 0.05, 0.1, 0.4, 1.0, 1.5, 2.0, 2.5, 3.0, 3.10, 3.1415926, 3.5, 4.0, 4.1888, 4.5, 5.0, 5.6549,
          6.0, 6.2831853]
GRID_H = [0.01, 0.05, 0.1, 0.4, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0]
UP = [round(0.1 * i, 3) for i in range(1, 121)]          # 0.1 .. 12.0
LO = [10 ** e for e in (-6, -5, -4, -3, -2, -1)]
KEYS_FAM = ("den_min", "chain_min", "gram_cond", "min_val", "pou_err", "c1_jump", "repro_err", "ok", "gate_ok",
            "limiting", "design_cond")
BLOCKS = ("families", "scale_scan", "scale_invariance", "shift", "substitution", "ranges", "mp_control",
          "scale", "thresholds", "repro_far", "pi_fine", "pi_exact", "dimensions")


def _pi_fine_scales() -> List[float]:
    out, s = [], 3.10
    while s <= 3.2005:                         # former accumulation s += 0.005 (kept: the cells are the same)
        out.append(s)
        s += 0.005
    return out


def specs(block: str) -> List[Dict[str, Any]]:
    if block == "families":
        return [dict(family=f, n=n) for n in NS for f in ("B", "T", "H", "Bspl2", "Bspl3")]
    if block == "scale_scan":
        return [dict(family=f, n=n, scale=s) for f, g in (("T", GRID_T), ("H", GRID_H)) for s in g for n in (10, 40)]
    if block == "scale_invariance":
        return [dict(family=f, n=n, scale=s) for f in ("T", "H") for s in (0.4, 2.0) for n in NS]
    if block == "shift":
        return [dict(kappa=k, n=n) for k in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0) for n in (10, 40)]
    if block == "substitution":
        return [dict(p=p, q=q, n=10) for p, q in ((1.0, 1.0), (1.0, 2.0), (1.0, 5.0), (2.0, 10.0))]
    if block == "ranges":
        return [dict(family="T"), dict(family="H"), dict(family="B")]
    if block == "mp_control":
        return [dict(kh=kh, n=20) for kh in (2.0, 3.0, 4.0, 5.0)]
    if block == "scale":
        return [dict(scale=s, n=n) for s in SCALES for n in (10, 40, 80)]
    if block == "thresholds":
        return [dict(family=f, c1_tol=t) for f in ("T", "H") for t in (1e-11, 1e-10)]
    if block == "repro_far":
        return [dict(family=f, scale=s, n=n) for f in ("T", "H") for s in (4.0, 5.0, 6.0, 8.0, 10.0) for n in (10, 40)]
    if block == "pi_fine":
        return [dict(scale=s) for s in _pi_fine_scales()]
    if block == "pi_exact":
        return [dict(label=lab, scale=v, n=n) for lab, v in (("pi (\u0442\u043e\u0447\u043d\u043e\u0435)", float(math.pi)),
                                                             ("3.1416 (\u0443\u0441\u0435\u0447\u0451\u043d\u043d\u043e\u0435)", 3.1416),
                                                             ("2pi (\u0442\u043e\u0447\u043d\u043e\u0435)", float(2 * math.pi)))
                for n in (10, 20, 40, 80)]
    if block == "dimensions":
        return [dict(n=n) for n in (10, 40, 80)]
    raise ValueError(f"basis-stability: unknown block {block!r}")


def _fam_row(m: Dict[str, Any]) -> Dict[str, Any]:
    r = {k: m[k] for k in KEYS_FAM if k in m}
    r["gate_ok"] = m["ok"]
    return r


def working_range(family: str, frame: str, ns=(10, 40)) -> Dict[str, Any]:
    """Working range: lower bound (reproduction <= 1e-11 and ok), upper bound (increasing pass up to
    the first failure, not bisection), the limiting indicator at the first failure (largest n) and the bound of
    nonnegativity (ok and min >= -1e-12)."""
    thr = 1e-11
    lower = None
    for s in LO:
        if all(m["repro_err"] <= thr and m["ok"] > 0.5 for m in (M.measure(family, n, s, frame=frame) for n in ns)):
            lower = s
            break
    upper = first_fail = None
    lim = ""
    for s in UP:
        if all(M.measure(family, n, s, frame=frame)["ok"] > 0.5 for n in ns):
            upper = s
        else:
            first_fail = s
            lim = M.measure(family, ns[-1], s, frame=frame)["limiting"]
            break
    nonneg = nonneg_fail = None
    for s in UP:
        ok = True
        for n in ns:
            m = M.measure(family, n, s, frame=frame)
            mv = m["min_val"]
            if not (m["ok"] > 0.5 and mv == mv and mv >= -1e-12):
                ok = False
                break
        if ok:
            nonneg = s
        else:
            nonneg_fail = s
            break
    return dict(family=family, lower=lower, upper=upper, first_fail=first_fail, limiting=lim, nonneg=nonneg,
                nonneg_fail=nonneg_fail, threshold=thr)


def borders(family: str, c1_tol: float, frame: str, ns=(10, 40)) -> Dict[str, Any]:
    """Upper bound at a given tolerance on the C^1 jump, other thresholds
    as in the gate; the first failing indicator is reported."""
    upper = fail = None
    lim = ""
    for s in UP:
        bad = ""
        for n in ns:
            m = M.measure(family, n, s, c1_tol=c1_tol, frame=frame)
            if m["limiting"]:
                bad = m["limiting"]
                break
        if not bad:
            upper = s
        else:
            fail, lim = s, bad
            break
    return dict(family=family, c1_tol=c1_tol, upper=upper, first_fail=fail, limiting=lim)


def mp_row(kh: float, n: int) -> Dict[str, Any]:
    """Control in high precision: reproduction residual of [phi]_1 at the interval midpoint for
    H_{k,k} in local coordinates, 50 digits."""
    import mpmath as mp
    mp.mp.dps = 50

    def phi_mp(t, k, deriv):
        if deriv == 0:
            return [mp.mpf(1), mp.sinh(k * t), mp.cosh(k * t)]
        return [mp.mpf(0), k * mp.cosh(k * t), k * mp.sinh(k * t)]

    def cross(u, v):
        return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]

    def dot(u, v):
        return sum(a * b for a, b in zip(u, v))

    h = mp.mpf(M.B_RIGHT - M.A_LEFT) / n
    k = mp.mpf(kh) / h
    nodes = [-h, mp.mpf(0), h, 2 * h]
    P = [phi_mp(u, k, 0) for u in nodes]
    Q = [phi_mp(u, k, 1) for u in nodes]
    D = [cross(P[i], Q[i]) for i in range(4)]
    A = []
    for i in range(3):
        num, den = dot(D[i + 1], P[i]), dot(D[i + 1], Q[i])
        A.append([P[i][j] - (num / den) * Q[i][j] for j in range(3)])
    t = h / 2
    F = phi_mp(t, k, 0)
    L, Mm = dot(D[1], A[2]), dot(D[0], A[1])
    Mx, R = dot(D[0], A[2]), dot(D[2], A[0])
    w_k = dot(D[1], F) / L
    w_km1 = dot(D[0], F) / Mm - (Mx / Mm) * w_k
    w_km2 = dot(D[2], F) / R
    got = w_km2 * A[0][1] + w_km1 * A[1][1] + w_k * A[2][1]
    scale = max(mp.mpf(1), abs(F[1]), max(abs(A[i][1]) for i in range(3)))
    return dict(kh=kh, n=n, repro_mp=float(abs(got - F[1]) / scale))


def _shift_pair(kappa: float, n: int, frame: str):
    """H_{k,k} computed twice: global frame (1, sinh kt, cosh kt) and with the origin moved to x_k."""
    g0 = M.hyp_frame(kappa, kappa, invariant=False)
    g1 = M.hyp_frame(kappa, kappa, invariant=True) if frame == "classical" else MB.LocalHyp(kappa)
    return g0, g1


def _measure_gen(gen, n: int) -> Dict[str, Any]:
    try:
        return M.indicators(M.make_basis(gen, n))
    except (FloatingPointError, ValueError, RuntimeError, ZeroDivisionError) as exc:
        return M.indicators_failed(f"{type(exc).__name__}: {exc}")


def _b_families(s, frame):
    f, n = s["family"], s["n"]
    if f.startswith("Bspl"):
        m = M.measure_bspline(n, 2 if f == "Bspl2" else 3)
        r = {k: m[k] for k in ("pou_err", "min_val", "design_cond", "gram_cond", "repro_err")}
        r.update(den_min=float("nan"), chain_min=float("nan"), c1_jump=float("nan"), gate_ok=1.0)
    else:
        r = _fam_row(M.measure(f, n, REF, frame=frame))
    r.update(family=f, n=n, scale=None if f in ("B", "Bspl2", "Bspl3") else REF)
    return r


def _b_scale_scan(s, frame):
    return {**_fam_row(M.measure(s["family"], s["n"], s["scale"], frame=frame)), **s}


def _b_scale_invariance(s, frame):
    m = M.measure(s["family"], s["n"], s["scale"], frame=frame)
    return {**s, **{k: m[k] for k in ("den_min", "chain_min", "gram_cond")}}


def _b_shift(s, frame):
    k, n = s["kappa"], s["n"]
    rec: Dict[str, Any] = dict(family="H", kappa=k, n=n, kh=k * (M.B_RIGHT - M.A_LEFT) / n)
    for tag, g in zip(("noshift", "shift"), _shift_pair(k, n, frame)):
        m = _measure_gen(g, n)
        rec[f"pou_{tag}"], rec[f"repro_{tag}"], rec[f"gate_{tag}"] = m["pou_err"], m["repro_err"], m["ok"]
    return rec


def _b_substitution(s, frame):
    p, q, n = s["p"], s["q"], s["n"]
    td = M.dense_grid(n, per=20)
    try:
        b0 = M.make_basis(M.hyp_frame(p, q, invariant=False), n)
        b1 = M.make_basis(M.hyp_frame(p, q, invariant=True), n)
        with torch.no_grad():
            W0, W1 = b0.dense(td), b1.dense(td)
        dv = float((W0 - W1).abs().max())
        pou1 = float((W1.sum(-1) - 1.0).abs().max())
        rep1 = M.indicators(b1)["repro_err"]
    except (FloatingPointError, ValueError, RuntimeError):
        dv = pou1 = rep1 = float("nan")
    return dict(p=p, q=q, n=n, basis_diff=dv, pou_shift=pou1, repro_shift=rep1, shift_legal=bool(dv < 1e-10))


def _b_ranges(s, frame):
    f = s["family"]
    if f != "B":
        return working_range(f, frame)
    rows = []
    for n in NS + [160, 320]:
        m = M.measure("B", n)
        rows.append(dict(n=n, gate_ok=m["ok"], repro_err=m["repro_err"], pou_err=m["pou_err"],
                         gram_cond=m["gram_cond"], design_cond=m["design_cond"]))
    return dict(family="B", note="\u043f\u0430\u0440\u0430\u043c\u0435\u0442\u0440\u0430 \u0444\u043e\u0440\u043c\u044b \u043d\u0435\u0442", rows=rows)


def _b_scale(s, frame):
    rec = {"scale": s["scale"], "n": s["n"]}
    vals = {}
    for f in ("B", "T", "H"):
        m = M.measure(f, s["n"], s["scale"], frame=frame)
        rec.update({f"gram_{f}": m["gram_cond"], f"design_{f}": m["design_cond"], f"repro_{f}": m["repro_err"],
                    f"ok_{f}": m["ok"]})
        vals[f] = m["gram_cond"]
    fin = [v for v in vals.values() if v == v and math.isfinite(v)]
    if len(fin) == 3:
        rec.update(spread_pct=100.0 * (max(fin) - min(fin)) / min(fin), ratio_T_B=vals["T"] / vals["B"],
                   ratio_H_B=vals["H"] / vals["B"])
    else:
        rec.update(spread_pct=float("nan"), ratio_T_B=float("nan"), ratio_H_B=float("nan"))
    return rec


def _b_repro_far(s, frame):
    m = M.measure(s["family"], s["n"], s["scale"], frame=frame)
    return {**s, "repro": m["repro_err"], "c1": m["c1_jump"], "pou": m["pou_err"]}


def _b_pi_fine(s, frame):
    rec = {"scale": round(s["scale"], 4)}
    for n in (10, 20, 40):
        m = M.measure("T", n, s["scale"], frame=frame)
        rec.update({f"ok_{n}": m["ok"], f"c1_{n}": m["c1_jump"], f"repro_{n}": m["repro_err"]})
    return rec


def _b_pi_exact(s, frame):
    m = M.measure("T", s["n"], s["scale"], frame=frame)
    return {**s, "ok": m["ok"], "c1": m["c1_jump"], "repro": m["repro_err"], "pou": m["pou_err"],
            "den_min": m["den_min"]}


def _b_dimensions(s, frame):
    from minimal_kan.baselines import BSplineBasis
    n = s["n"]
    return dict(n=n, minimal=n + 2, bspline_k2=BSplineBasis(n, 2).n_basis, bspline_k3=BSplineBasis(n, 3).n_basis)


_BLOCKS = {
    "families": _b_families, "scale_scan": _b_scale_scan, "scale_invariance": _b_scale_invariance,
    "shift": _b_shift, "substitution": _b_substitution, "ranges": _b_ranges,
    "mp_control": lambda s, frame: mp_row(s["kh"], s["n"]), "scale": _b_scale,
    "thresholds": lambda s, frame: borders(s["family"], s["c1_tol"], frame), "repro_far": _b_repro_far,
    "pi_fine": _b_pi_fine, "pi_exact": _b_pi_exact, "dimensions": _b_dimensions,
}


def compute(block: str, spec: Dict[str, Any], frame: str = "local") -> Dict[str, Any]:
    """One row of ``block`` (former raw shape; the former 'config', 'gate_repro', 'gate_reasons' are not
    recomputed)."""
    fn = _BLOCKS.get(block)
    if fn is None:
        raise ValueError(f"basis-stability: unknown block {block!r}")
    return fn(dict(spec), frame)
