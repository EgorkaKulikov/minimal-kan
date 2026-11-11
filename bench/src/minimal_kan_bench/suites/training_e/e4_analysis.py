"""Analysis kind ``shape-tolerance`` (former E4 scripts: the derived quantities of ``run_e4_shape.py``,
``run_e4_tolerance.py``, ``run_e4_tolerance_lower.py``, ``run_e4_two_regimes.py`` and ``run_e4b_init.py``).

The result mirrors the former raw files: ``shape`` (scan, widths, boundary, l8), ``tolerance`` (rows, summary),
``tolerance_lower`` (list), ``two_regimes`` (regimes, contamination), ``init`` (list of E4b rows), plus
``summary``.  Formulas copied from the former scripts: gains G = E(B) / E(variant) with the machine floor
(``safe_ratio``, floor 1e-13); width = range of multipliers with error <= 10 max(min, floor); tolerance = range of
multipliers where E1(variant) < E1(B); observed order log(e_i / e_i+1) / log(n_i+1 / n_i); an E1 cell is
'contaminated' when E1 / max(E0, floor) > 1e3.

analysis.yaml: kind, floor (1e-13), init_targets, init_g0, init_schemes (former presentation order).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

FAM_TARGET = {"T": "harm1d", "H": "exp1d"}


def safe_ratio(num: float, den: float, floor: float) -> Tuple[float, bool]:
    if not (math.isfinite(num) and math.isfinite(den)):
        return float("nan"), True
    return num / max(den, floor), den < floor


def width_at_10x(curve, floor: float):
    ok = [(f, e) for f, e in curve if math.isfinite(e)]
    if not ok:
        return (float("nan"),) * 4
    emin = min(e for _, e in ok)
    thr = 10.0 * max(emin, floor)
    good = [f for f, e in ok if e <= thr]
    if not good:
        return (float("nan"),) * 4
    return (min(good), max(good), min(good), max(good))


def order(errs, ns):
    out = []
    for i in range(len(ns) - 1):
        if errs[i] > 0 and errs[i + 1] > 0:
            out.append(math.log(errs[i] / errs[i + 1]) / math.log(ns[i + 1] / ns[i]))
    return out


def _name(target: str) -> str:
    return target.split(":", 1)[1] if ":" in target else target


def _collect(records):
    by: Dict[str, Dict[tuple, Dict[str, Any]]] = {}
    for r in records:
        if r.get("status") != "ok":
            continue
        f = r.get("factors") or {}
        key = (r["method"], _name(r["target"]), int(f["n"]), f.get("x"), f.get("block"), f.get("scheme"),
               f.get("g0"))
        by.setdefault(f["part"], {})[key] = r
    return by


def _shape(P, floor):
    scan, widths, bnd, l8 = [], [], [], []
    rows_sc = P.get("scan", {})
    for fam in ("T", "H"):
        ks = sorted((k for k in rows_sc if k[0] == fam), key=lambda k: (k[2], k[3]))
        for n in sorted({k[2] for k in ks}):
            rows = []
            for k in (k for k in ks if k[2] == n):
                r = rows_sc[k]
                m, val = r["metrics"], r["factors"]["value"]
                rows.append(dict(family=fam, target=k[1], n=n, mult=k[3], value=val, shape_scale=val * (2.0 / n),
                                 e0=m["e0"], e1=m["e1"], gate_ok=m["gate"],
                                 reasons="; ".join(r["node"]["reasons"]) if not m["gate"] else ""))
            scan += rows
            w0 = width_at_10x([(r["mult"], r["e0"]) for r in rows], floor)
            w1 = width_at_10x([(r["mult"], r["e1"]) for r in rows], floor)
            widths.append(dict(family=fam, target=FAM_TARGET[fam], n=n, e0_lo=w0[0], e0_hi=w0[1], e1_lo=w1[0],
                               e1_hi=w1[1]))
    for k in sorted(P.get("bound", {}), key=lambda k: k[3]):
        r = P["bound"][k]
        m = r["metrics"]
        bnd.append(dict(gh=k[3], gamma=r["factors"]["value"], gate_ok=m["gate"], e0=m["e0"], e1=m["e1"],
                        reasons="; ".join(r["node"]["reasons"])))
    for k in sorted(P.get("l8", {}), key=lambda k: (k[3], k[2])):
        m = P["l8"][k]["metrics"]
        l8.append(dict(gh=k[3], n=k[2], e0=m["e0"], e1=m["e1"]))
    return dict(scan=scan, widths=widths, boundary=bnd, l8=l8)


def _tolerance(P, floor):
    T = P.get("tol", {})
    rows, summary = [], []
    for fam in ("T", "H"):
        tg = FAM_TARGET[fam]
        for n in sorted({k[2] for k in T if k[0] == fam}):
            b = T[("B", tg, n, None, None, None, None)]["metrics"]
            b0, b1 = b["e0"], b["e1"]
            for k in sorted((k for k in T if k[0] == fam and k[2] == n), key=lambda k: k[3]):
                r = T[k]
                e0, e1 = r["metrics"]["e0"], r["metrics"]["e1"]
                g0, f0 = safe_ratio(b0, e0, floor)
                g1, f1 = safe_ratio(b1, e1, floor)
                rows.append(dict(family=fam, target=tg, n=n, mult=k[3], value=r["factors"]["value"], e0=e0, e1=e1,
                                 base_e0=b0, base_e1=b1, gain_e0=g0, gain_e1=g1, floored=f0 or f1,
                                 better=math.isfinite(e1) and e1 < b1))
    for fam in ("T", "H"):
        for n in sorted({r["n"] for r in rows if r["family"] == fam}):
            sub = [r for r in rows if r["family"] == fam and r["n"] == n]
            good = [r["mult"] for r in sub if r["better"]]
            exact = [r for r in sub if abs(r["mult"] - 1.0) < 1e-9]
            p10 = [r for r in sub if abs(r["mult"] - 1.1) < 1e-9]
            summary.append(dict(family=fam, target=FAM_TARGET[fam], n=n, lo=min(good) if good else None,
                                hi=max(good) if good else None,
                                gain_exact=exact[0]["gain_e1"] if exact else None,
                                gain_10pct=p10[0]["gain_e1"] if p10 else None))
    return dict(rows=rows, summary=summary)


def _lower(P):
    L = P.get("lower", {})
    out = []
    for k in sorted((k for k in L if k[0] == "T"), key=lambda k: k[3]):
        base = L[("B", k[1], k[2], None, None, None, None)]["metrics"]["e0"]
        v = L[k]["metrics"]["e0"]
        out.append(dict(mult=k[3], n=k[2], e0=v, base=base, better=(v == v) and v < base))
    return out


def _two_regimes(P, floor):
    R = P.get("reg", {})
    regimes, contamination = [], []
    for regime in ("N1", "N2"):
        for fam in ("T", "H"):
            tg = FAM_TARGET[fam]
            xs = sorted({k[3] for k in R if k[0] == fam})
            x = 1.0 if regime == "N1" else next(v for v in xs if v != 1.0)
            rows = []
            for n in sorted({k[2] for k in R if k[0] == fam}):
                b = R[("B", tg, n, None, None, None, None)]["metrics"]
                g = R[(fam, tg, n, x, None, None, None)]["metrics"]
                g0, _ = safe_ratio(b["e0"], g["e0"], floor)
                if regime == "N1":
                    g1, _ = safe_ratio(b["e1"], g["e1"], floor)
                    rows.append(dict(n=n, e0_base=b["e0"], e0_match=g["e0"], e1_base=b["e1"], e1_match=g["e1"],
                                     g0=g0, g1=g1))
                else:
                    rows.append(dict(n=n, e0_base=b["e0"], e0_match=g["e0"], g0=g0))
            reg = dict(regime=regime, family=fam, target=tg, rows=rows)
            if regime == "N1":
                ns = [r["n"] for r in rows]
                reg.update(ord_base=order([r["e0_base"] for r in rows], ns),
                           ord_match=order([r["e0_match"] for r in rows], ns),
                           ord_gain=order([r["g0"] for r in rows], ns))
            regimes.append(reg)
    for reg in regimes:
        if reg["regime"] != "N1":
            continue
        for r in reg["rows"]:
            ratio = r["e1_match"] / max(r["e0_match"], floor)
            contamination.append(dict(family=reg["family"], n=r["n"], e0=r["e0_match"], e1=r["e1_match"],
                                      ratio=ratio, contaminated=ratio > 1e3))
    return dict(regimes=regimes, contamination=contamination)


def _init(P, spec):
    I = P.get("init", {})
    tgts = list(spec.get("init_targets", ["poly1d", "harm1d", "exp1d", "mixed1d"]))
    g0s = list(spec.get("init_g0", ["trig", "poly", "piecewise"]))
    schemes = list(spec.get("init_schemes", ["coef", "function"]))
    n = next(iter({k[2] for k in I}), None)
    out = []

    def row(blk, sch, g0, t, fam):
        m = I[(fam, t, n, None, blk, sch, g0)]["metrics"]
        r = dict(scheme=sch, g0=g0, target=t, family=fam, err=m["err"], gate_ok=m["gate"], resid=m["resid"])
        if "spread" in m:
            r["spread"] = m["spread"]
        out.append(r)
    for sch in schemes:
        for t in tgts:
            for fam in ("B", "T", "H"):
                row(1, sch, "trig", t, fam)
    for t in tgts:
        for g0 in g0s:
            for fam in ("B", "T", "H"):
                row(3, "function", g0, t, fam)
    return out


def _best(rows, **sel) -> str:
    e = {r["family"]: r["err"] for r in rows if all(r[k] == v for k, v in sel.items()) and math.isfinite(r["err"])}
    return min((v, k) for k, v in e.items())[1] if e else "-"


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    floor = float(spec.get("floor", 1e-13))
    P = _collect(records)
    res: Dict[str, Any] = {"kind": "shape-tolerance"}
    res["shape"] = _shape(P, floor)
    res["tolerance"] = _tolerance(P, floor)
    res["tolerance_lower"] = _lower(P)
    res["two_regimes"] = _two_regimes(P, floor)
    res["init"] = _init(P, spec)
    lines = []
    for s in res["tolerance"]["summary"]:
        lines.append(f"tolerance {s['family']} n={s['n']}: E1 below B for multipliers [{s['lo']}, {s['hi']}]")
    for c in res["two_regimes"]["contamination"]:
        lines.append(f"two-regimes {c['family']} n={c['n']}: E1/E0 = {c['ratio']:.3g}, "
                     f"contaminated={c['contaminated']}")
    rej = [b["gh"] for b in res["shape"]["boundary"] if not b["gate_ok"]]
    lines.append(f"boundary gamma*h rejected by the gate: {rej}")
    lo = [r["mult"] for r in res["tolerance_lower"] if r["better"]]
    lines.append(f"tolerance lower edge (n=20, E0): T better than B for multipliers {lo}")
    rows = res["init"]
    agree = sum(_best(rows, scheme="coef", g0="trig", target=t) == _best(rows, scheme="function", g0="trig",
                                                                         target=t)
                for t in spec.get("init_targets", ["poly1d", "harm1d", "exp1d", "mixed1d"]))
    lines.append(f"init: best family equal for 'coef' and 'function' on {agree} targets")
    for t in spec.get("init_targets", ["poly1d", "harm1d", "exp1d", "mixed1d"]):
        bs = [_best(rows, scheme="function", g0=g, target=t) for g in spec.get("init_g0", ["trig", "poly",
                                                                                          "piecewise"])]
        lines.append(f"init g0 {t}: best {'/'.join(bs)} -> {'stable' if len(set(bs)) == 1 else 'SHIFT'}")
    res["summary"] = lines
    return res
