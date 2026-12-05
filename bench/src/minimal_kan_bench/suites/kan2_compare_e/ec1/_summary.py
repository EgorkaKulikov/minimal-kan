"""EC1-summary.txt from the pair records (former experiments/kan2/scripts/summarize_ec1.py, line for line).
The forecast table of plan p4 §6 is read from analysis.yaml (``forecast_p4``), copied from plan p4
(frozen before the run)."""
from __future__ import annotations

from ....common.jsonio import jsonable

import math
import re
from collections import Counter as C

from . import _classify as D
from ._summary_tail import tail as _tail

O = {"WIN": "WIN", "A-4": "A-4", "not_comparable": "NC"}
PAT = re.compile(r"(WIN|A-4|NC|—)(?: \(dense\.→(WIN|A-4|NC)\))?")


def fm(N):
    return ">256" if N is None else str(N)


def summary(P, LV, partial, stored_censor, forecast_md):
    """P: pairs (target, par, records, dense_n, summary) in the former order. Returns (lines, censor)."""
    # Accept both the original frozen forecast labels and their English display.
    forecast_md = forecast_md.replace("\u043d/\u0441", "NC").replace("\u043f\u043b\u043e\u0442\u043d.", "dense.")
    pr = {(p["target"], p["par"]): p for p in P}
    ix = {k: p["summary"] for k, p in pr.items()}
    TS = list(dict.fromkeys(p["target"] for p in P))
    o = []
    w = o.append
    NT = lambda t, v, k, f="N_tol": fm(ix[(t, v)][k][f]) if (t, v) in ix else "."  # noqa: E731
    EK = [k for k in ix[(TS[0], "B")] if k[:2] == "E@"]
    R = [r for p in P for r in p["records"] + list(p.get("dense_n", {}).values())]
    v = [float(r.get(k, "nan")) for r in R for k in ("E", "E_d1", "E_d2")]
    w("== integrity: pairs %d %s; records %d (scan+aux+dense); errors %d; NaN %d; inf %d; partial %s; censor %d" % (
        len(P), dict(C(p["par"] for p in P)), len(R), sum("error" in r for r in R), sum(map(math.isnan, v)),
        sum(map(math.isinf, v)), partial, len(stored_censor)))
    try:
        cens = D.classify(ix, lambda t, s, M, z: pr[(t, s)]["dense_n"]["%d:%s" % (M, z)], LV)
        same = jsonable(cens) == stored_censor
    except KeyError as ex:
        cens, same = stored_censor, "uncached %s; stored used" % ex
    w("classify(cache) == stored censor: %s" % same)
    w(D.report(cens))
    cl = lambda t, s, x, k: next((e for e in cens if (e["target"], e["spec"], e["X"], e["metric"]) == (t, s, x, k)), {})  # noqa: E731,E501
    H = [e for e in cens if e["role"] == "hyp"]
    w("== H-EC1: target spec X tau | N_s N_x (A-28) | strict | Nx/Ns | outcome [strict] | excl | fu s,x | ill s,x | dense")
    for e in H:
        t, m, s, x = e["target"], e["metric"], e["spec"], e["X"]
        a, b = e.get("dense", (e["N_s"], e["N_x"]))
        w("%-9s %-10s %-3s %-6s | %4s %4s | %4s %4s | %s | %s [%s] | %s | %d,%d | %d,%d | %s" % (
            t, s, x, m[2:], fm(e["N_s"]), fm(e["N_x"]), NT(t, s, m, "N_tol_strict"), NT(t, x, m, "N_tol_strict"),
            "%.2f" % (b / a) if a and b else "-", e["outcome"], e["outcome_strict"], e["excl"] or "-", *e["fu"],
            *e["ill"], "%s scan %s" % (e["dense"], e["outcome_scan"]) if "dense" in e else "-"))
    K = [e for e in H if not e["excl"]]
    F = [e for e in K if e["outcome"] == "A-4"]
    w("counts: kept %d of %d %s; excluded %s" % (len(K), len(H), dict(C(e["outcome"] for e in K)),
                                                dict(C(e["excl"] for e in H if e["excl"]))))
    w("H-EC1 verdict: " + ("REFUTED, %d cell(s): " % len(F) + "; ".join(
        "%s %s vs %s %s" % (e["target"], e["spec"], e["X"], e["metric"]) for e in F) if F else "not refuted"))
    w("== forecast p4 §6 / fact N_tol: B d+ d- hat RBF | vs B d+;d-;hat: fc scan(dense)/fact scan(dense) match scan,final")
    for c in ([s.strip() for s in ln.strip().strip("|").split("|")] for ln in forecast_md.splitlines()):
        if len(c) != 10 or (c[0], "B") not in pr:
            continue
        t, k = c[0], "E@" + c[1]
        sd = ["B", "spec+0.05", "spec-0.05", "spec_hat" if t[:2] == "f2" else "spec_hat_n", "RBF"]
        vs = []
        for (fs, fd), s in zip(PAT.findall(c[8]), sd[1:4]):
            e = cl(t, s, "B", k)
            if fs == "—" or not e:
                vs.append("—")
                continue
            a, b = O[e.get("outcome_scan", e["outcome"])], O[e["outcome"]]
            vs.append("%s(%s)/%s(%s) %s,%s" % (fs, fd or "-", a, b if "dense" in e else "-", "YN"[fs != a],
                                               "YN"[(fd or fs) != b]))
        r = cl(t, "spec+0.05", "RBF", k)
        w("%-9s %-6s | %s | %s | RBF fc %s fact %s" % (t, c[1], " ".join("%s/%s" % (f, NT(t, s, k)) for f, s in zip(
            c[2:7], sd)), " ; ".join(vs), c[9], r.get("excl") or r.get("outcome")))
    _tail(w, P, pr, ix, TS, EK, NT, cens)
    # The serialized historical analysis is immutable; only its display is localized.
    legacy = [line.replace("NC", "\u043d/\u0441")
                  .replace("RBF fc ceiling", "RBF fc \u043f\u043e\u0442\u043e\u043b\u043e\u043a") for line in o]
    return legacy, cens


def english_summary(text):
    """Translate only the rendered presentation of a historical EC1 summary."""
    return text.replace("\u043d/\u0441", "NC").replace("RBF fc \u043f\u043e\u0442\u043e\u043b\u043e\u043a", "RBF fc ceiling")
