"""Analysis kind ``ode-collocation``: the former make_tables_es.py tables (ES1-*.md, ES3-odes.md) and the
verdicts of summarize_es.py / summarize_es_r4.py (H-ES1, H-ES3.1, A-17 outcomes), from stored records."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List

import numpy as np

MACH, FAIL = 1e-13, 0.5
GENS1, GRIDS1 = ["B", "TE", "EP", "CB3", "CHEB"], ["uniform", "shishkin_right", "geometric"]


def _flat(records: List[Dict[str, Any]], part: str):
    ok, bad = [], []
    for r in sorted(records, key=lambda r: r.get("_order", 0)):
        fac = r["factors"]
        d = dict(fac, gen=r["method"].split(":", 1)[1], **r["metrics"])
        d["f" if part == "ES1" else "problem"] = r["target"].split(":", 1)[1]
        (ok if r["node"].get("status") == "ok" else bad).append(dict(d, error=r["node"].get("error")))
    return ok, bad


def fmt(v):
    return "—" if v is None or not math.isfinite(v) else f"{v:.1e}"


def outcome(e_ref, e):
    if e_ref is None or e is None:
        return "n/a"
    if min(e_ref, e) < MACH:
        return "machine precision"
    r = e_ref / e
    return f"WIN {r:.1f}" if r >= 2 else (f"LOSS {r:.2f}" if r <= .5 else f"PARITY {r:.2f}")


def table(rows, cols, get, title):
    s = [f"\n**{title}**\n", "| | " + " | ".join(map(str, cols)) + " |", "|" + "---|" * (len(cols) + 1)]
    s += ["| " + str(rw) + " | " + " | ".join(get(rw, c) for c in cols) + " |" for rw in rows]
    return s


def _bad(r):
    return any(x is not None and (not math.isfinite(x) or x >= FAIL) for x in (r["E"], r.get("E_layer")))


def _es1_tables(recs, errs):
    out = {}
    idx = {(r["f"], r["scheme"], r["grid"], r["eps"], r["N"], r["gen"]): r for r in recs}
    eN = sorted({(r["eps"], r["N"]) for r in recs}, key=lambda p: (-p[0], p[1]))
    for m in ["E_layer", "E", "E_out", "E_d1", "E0_layer", "cond"]:
        L = [f"# ES1: {m}"]
        for f, s, g in [(f, s, g) for f in ("f1", "f2") for s in ("quarter", "mid", "node04") for g in GRIDS1]:
            gt = lambda rw, c, f=f, s=s, g=g: fmt(idx.get((f, s, g) + rw + (c,), {}).get(m))  # noqa: E731
            L += table(eN, GENS1, gt, f"{f}, {s}, {g}; rows (eps, N)"
                       + ("; CB3 for reference (plan §2)" if g != "uniform" else ""))
        out[f"ES1-{m}.md"] = "\n".join(L) + "\n"
    L = ["# H-ES1: TE vs B by E_layer (A-4), f2, eps*N <= 1"]
    ok = True
    for s in ("quarter", "node04"):
        def gt(rw, g, s=s):
            nonlocal ok
            b, t = (idx.get(("f2", s, g) + rw + (k,), {}).get("E_layer") for k in ("B", "TE"))
            o = outcome(b, t)
            ok = ok and o.startswith("WIN")
            return o
        L += table([p for p in eN if p[0] * p[1] <= 1], GRIDS1, gt, f"scheme {s}")
    L.append(f"\nH-ES1 verdict: {'not refuted' if ok else 'REFUTED'}")
    L += ["\n# f1 identity check (TE, rule 20): max E over cells = " + fmt(max(
        [r["E"] for r in recs if r["f"] == "f1" and r["gen"] == "TE"], default=float("nan")))]
    L += ["\n# Two-factor decomposition of log10 E_layer (B,TE,EP x grids), f2",
          "| scheme | eps | N | SS_gen | SS_grid | SS_res | leading |", "|---|---|---|---|---|---|---|"]
    for s in ("quarter", "node04"):
        for e, N in eN:
            Y = np.array([[math.log10(max(idx.get(("f2", s, g, e, N, k), {}).get("E_layer", np.nan), 1e-16))
                           for g in GRIDS1] for k in ("B", "TE", "EP")])
            if not np.isfinite(Y).all():
                L.append(f"| {s} | {e:g} | {N} | — | — | — | excluded |")
                continue
            mu, rg, cg = Y.mean(), Y.mean(1), Y.mean(0)
            sg, sr = 3 * ((rg - mu) ** 2).sum(), 3 * ((cg - mu) ** 2).sum()
            se = ((Y - rg[:, None] - cg[None, :] + mu) ** 2).sum()
            L.append(f"| {s} | {e:g} | {N} | {sg:.2f} | {sr:.2f} | {se:.2f} | {'gen' if sg > sr else 'grid'} |")
    L += ["\n# errors", *[f"- {r['f']} {r['eps']} {r['N']} {r['grid']} {r['scheme']} {r['gen']}: {r['error']}"
                          for r in errs]]
    out["ES1-hypothesis.md"] = "\n".join(L) + "\n"
    return out, ok, idx


def _es1_a17(recs, idx):
    """summarize_es_r4.py: H-ES1 outcomes with A-17 (failed cell: E or E_layer >= 0.5), fail counts."""
    out = Counter()
    for (f, s, g, e, N, k), te in sorted(idx.items(), key=str):
        if f != "f2" or k != "TE" or s not in ("quarter", "node04") or e * N > 1:
            continue
        b = idx[(f, s, g, e, N, "B")]
        fb, ft, r = _bad(b), _bad(te), b["E_layer"] / te["E_layer"]
        if fb or ft:
            o = "WIN (B fail)" if fb and not ft else ("LOSS (TE fail)" if ft and not fb else "both fail")
        else:
            o = "WIN" if r >= 2 else ("LOSS" if r <= .5 else "PARITY")
        out[f"{s}|{o}"] += 1
    fails = {}
    for g in GRIDS1:
        for k in ("B", "TE"):
            for nm, sc in (("q+n04", ("quarter", "node04")), ("all", ("quarter", "node04", "mid"))):
                c = [r for r in recs if r["eps"] <= 1e-3 and r["grid"] == g and r["gen"] == k and r["scheme"] in sc]
                if c and not (k == "TE" and nm == "all"):
                    fails[f"{g}|{k}|{nm}"] = [sum(map(_bad, c)), len(c)]
    return {"outcomes": dict(sorted(out.items())), "fail_eps_le_1e-3": fails}


def _es3(recs, errs):
    by = defaultdict(dict)
    for r in recs:
        by[(r["problem"], r["eps"], r["grid"])][(r["N"], r["gen"])] = r
    L = ["# ES3"]
    for key in sorted(by, key=str):
        d = by[key]
        Ns = sorted({k[0] for k in d})
        gens = list(dict.fromkeys(k[1] for k in d))
        for m in ["E", "E_d1", "E_d2", "E0", "cond"]:
            L += table(Ns, gens, lambda N, g, d=d, m=m: fmt(d.get((N, g), {}).get(m)), f"{key}: {m}")
    d = by.get(("d", None, "uniform"), {})
    pairs = [("B", "T3"), ("B", "T1"), ("T1", "T3")]
    L += table(sorted({k[0] for k in d}), [f"{p}->{q}" for p, q in pairs],
               lambda N, c: outcome(*(d.get((N, g), {}).get("E") for g in c.split("->"))),
               "H-ES3 (d): outcome E_ref -> E (A-4)")
    L += ["\n# errors", *[f"- {r['problem']} {r['eps']} {r['N']} {r['gen']}: {r['error']}" for r in errs]]
    h31 = {}
    for pid, g in (("a", "H"), ("b", "ET"), ("c", "T3")):
        rs = [r for r in recs if r["problem"] == pid and r["gen"] == g]
        h31[f"{pid}/{g}"] = {"n": len(rs), "max_E": max(r["E"] for r in rs),
                             "n_E_ge_1e-13": sum(r["E"] >= MACH for r in rs)}
    verdict = "not refuted" if all(v["n_E_ge_1e-13"] == 0 for v in h31.values()) else "REFUTED"
    return {"ES3-odes.md": "\n".join(L) + "\n"}, {"H-ES3.1": h31, "verdict": verdict,
                                                  "failed_A17": sum(map(_bad, recs))}


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    part = spec.get("part", "ES1")
    ok, bad = _flat(records, part)
    res: Dict[str, Any] = {"kind": "ode-collocation", "part": part, "n_ok": len(ok), "n_error": len(bad)}
    if part == "ES1":
        tabs, verdict, idx = _es1_tables(ok, bad)
        te = [r["E"] for r in ok if r["f"] == "f1" and r["gen"] == "TE"]
        res.update({"H-ES1": "not refuted" if verdict else "REFUTED", "A-17": _es1_a17(ok, idx),
                    "f1_TE_identity": {"n": len(te), "max_E": max(te), "n_E_ge_1e-13": sum(e >= MACH for e in te)},
                    "failed_A17_by_gen": dict(sorted(Counter(r["gen"] for r in ok if _bad(r)).items()))})
    else:
        tabs, v = _es3(ok, bad)
        res.update(v)
    # Keep historical serialized table text stable; render English at the presentation boundary.
    res["tables"] = {name: text.replace("machine precision", "\u043c\u0430\u0448\u0438\u043d\u043d\u044b\u0439 \u0443\u0440\u043e\u0432\u0435\u043d\u044c")
                           .replace("CB3 for reference (plan §2)", "CB3 \u0441\u043f\u0440\u0430\u0432\u043e\u0447\u043d\u043e (\u043f\u043b\u0430\u043d §2)")
                     for name, text in tabs.items()}
    res["summary"] = [f"{part}: ok {len(ok)}, errors {len(bad)}; "
                      + (f"H-ES1 {res['H-ES1']}" if part == "ES1" else f"H-ES3.1 {res['verdict']}")]
    return res


def render(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    return {name: text.replace("\u043c\u0430\u0448\u0438\u043d\u043d\u044b\u0439 \u0443\u0440\u043e\u0432\u0435\u043d\u044c", "machine precision")
                      .replace("CB3 \u0441\u043f\u0440\u0430\u0432\u043e\u0447\u043d\u043e (\u043f\u043b\u0430\u043d §2)", "CB3 for reference (plan §2)")
            for name, text in res["tables"].items()}
