"""EX-summary.txt (former summarize_ex.py, non-probe branch) from EX1 / EX2 records, the stored EC1 pair summaries,
the stored EX2 timing file (t_tol column; timing is never recomputed here) and the stored EX3 result (section EX3,
migrated with suite edge_structure_e; only formatted here so that the file is reproduced whole)."""
from __future__ import annotations

import math
from collections import Counter

from . import _sumlib as SL

TR_FILES = ["EX2-EX2_train_s1-4.json", "EX2-EX2_train_s5-7.json", "EX2-EX2_train_s8-10.json"]
EXP = dict(ex1=13, lsq=14, tr=110, ex3=160)


def summary_text(pairs, cens, doc, lq, tr, tim, e3):
    L, bad = [], []
    P = L.append
    P("# EX summary (EX run)")
    L += SL.ex1_lines(cens)[0]
    P("## EX2 = EC5: ET(1,5) [1,1]; tau_t=%s (A-44 b); tau_pre=%s (descriptive, predetermined); MLP 13 params" % (
        doc.get("tau_t"), doc.get("tau_pre")))
    row = None
    if tr:
        cells, rec, hh, tl = row = SL.ex2_row(doc, tr, tim)

        def col(k):
            return dict(Counter(c[k] for c in cells))
        P("| class x L x mode | E (A-4 + sign) | N_tol 1e-4; 1e-6 | t_tol | interpretability, descriptive (A-47 N2) | basis |")
        P("| ET(1,5); [1,1]; theta_n, delta+-0.05 vs B, CB3, CHEB, RBF-w | %s | %s; %s | %s | %s | %s |" % (
            col("E"), col("N_tol E@0.0001"), col("N_tol E@1e-06"), col("t_tol"), col("interp"), ", ".join(TR_FILES)))
        P("recommendation (EC4: single outcome over E, N_tol, t_tol cells): %s; H-EC5 (theta_n vs B): %s" % (rec, hh))
        P("EC5 row (A-47 N2): three measured quantities (E, N_tol, t_tol: A-4, H-EC5, recommendation) + structural "
          "description of the fourth (interpretability: e_theta^fit follows E, e_fit/E~0.02-0.03, not independent; direct reading)")
        P("t_tol pairwise tau (A-45 B1): " + ", ".join("%s %s" % (k, "%.3g" % x if x not in (None, math.inf) else x)
                                                       for k, x in sorted(tl.items())))
        P("STLSQ-oracle (secondary, does not discriminate): cls_ok " + str(dict(Counter((r["variant"], r["stlsq"]["cls_ok"])
                                                                                       for r in tr if "stlsq" in r))))
        P("direct reading without fit (structural property, spec only; others: %s): " % (
            next((r["dir_note"] for r in tr if "dir_note" in r), "-"),) + str(
            {q: SL.med(r["e_al_dir"] for r in tr if r["variant"] == q and "e_al_dir" in r) for q in SL.SPEC}))
        for c in cells:
            P("  " + " ".join("%s=%s" % kv for kv in c.items()))
    P("## EX3 H-EC3y: %s" % (e3["H"] if e3 else "no data (run ex3_extended.py)"))
    for k, u in (e3 or {}).get("cells", {}).items():
        P("  %s: E<=1e-3 ok %s/%s -> %s; E<=1e-2 (descriptive, numbers only, A-46, A-47 n3): ok %s;%s" % (
            k, u.get("n_ok_1e3"), u["n"], u.get("status_final", u["status"]), u["n_ok"], u.get("txt", "")))
    P("## integrity")
    n3 = len((e3 or {}).get("records", []))
    for k, n in (("ex1", len(pairs)), ("lsq", len(lq)), ("tr", len(tr)), ("ex3", n3)):
        if n != EXP[k]:
            bad.append("%s: %d records, expected %d" % (k, n, EXP[k]))
    nan = [(r["variant"], r.get("seed")) for r in lq + tr if r.get("status", "ok") == "ok"
           and not math.isfinite(r.get("E", r.get("E_lsq", 0.)))]
    nan += [(p["target"], r["N"]) for p in pairs for r in p["records"] if not math.isfinite(r["E"]) and "error" not in r]
    for nm, ks in (("ex1", [(p["target"], p["par"]) for p in pairs]), ("lsq", [(r["variant"], r["data_seed"]) for r in lq]),
                   ("tr", [(r["variant"], r["seed"]) for r in tr])):
        bad += ["%s duplicate %s" % (nm, k) for k, m in Counter(ks).items() if m > 1]
    bad += ["NaN %s" % (x,) for x in nan]
    err = [(r["variant"], r["seed"], r.get("error")) for r in tr if r.get("status") == "error"]
    P("errors (failures, recorded): %s" % (err or "none"))
    P("INTEGRITY %s %s" % ("FAIL" if bad else "PASS", bad or ""))
    return "\n".join(L) + "\n", row, bad
