"""ES4 part of the former summaries (summarize_es24.es4 and the ES4 part of es24_extra_stats)."""
from __future__ import annotations

from ._summary_es2 import F, N, a4, et, md, mE


def es4(by_prob, o):
    """by_prob: {"f1"|"f2"|"ET": [config records in stored order]}."""
    o.p("== ES4: A-4 vs m1 E(delta=0)")
    H = dict(i=[], ii=[], iii=[], iv=[])
    for p in ("f1", "f2", "ET"):
        for c0 in by_prob[p]:
            c, M2, M3 = f"{p} eps={c0['eps']} {c0['grid']}", c0["mode2"], c0["mode3"]
            z = [r for r in c0["mode1"] if r["delta"] == 0][0]["E"]
            o.p(f"-- {c} th*={c0['th_true']} m1", *(f"{r['axis']}:{r['delta']}:{F(r['E'])}" for r in c0["mode1"]))
            o.p("   slopes", {k: round(v, 3) for k, v in c0["slopes"].items()})
            H["i"] += [v for k, v in c0["slopes"].items() if k.endswith("_E0") and p != "f2"]
            g = c0.get("neg_control")
            if g:
                o.p(f"   neg: th={g['th']} eth={F(et(g))} E={F(g['E'])} J={F(g['J'])} J*={F(g['J_true'])}")
                H["iv"] += [et(g)] * (p == "f2")
            for s in sorted({r["sigma"] for r in M2}):
                R = [r for r in M2 if r["sigma"] == s]
                e, E = md([et(r) for r in R if r["E"] < .5]), mE(R, lambda r: r["E"])
                o.p(f"   m2 s={s}: eth={F(e)} E={F(E)} {a4(z, E)} f={N(R, lambda r: r['E'] >= .5)}")
                if p == "f2" and s == .01:
                    H["iii"].append((e is not None and e > .01 and a4(z, E) == "LOSS", c))
                for mu in sorted({r["mu"] for r in M3}):
                    R = [r for r in M3 if r["sigma"] == s and r["mu"] == mu]
                    e, Ec = md([et(r) for r in R]), mE(R, lambda r: r["colloc_E"])
                    Ej = mE(R, lambda r: r["joint_E"])
                    o.p(f"   m3 mu={mu} s={s}: eth={F(e)} colloc_E={F(Ec)} {a4(z, Ec)} joint_E={F(Ej)} {a4(z, Ej)}")
                    H["ii"].append((e < .01 and a4(z, Ec) == "PARITY", f"{c} mu={mu} s={s}"))
    i = H["i"]
    r = dict(i=all(.8 <= v <= 1.2 for v in i), ii=all(x for x, _ in H["ii"]),
             iii=all(x for x, _ in H["iii"]), iv=max(H["iv"]) > .1)
    o.p(f"== H-ES4 (i) E0 slopes f1+ET n={len(i)} min={min(i):.3f} max={max(i):.3f}")
    res = {"H-ES4": r, "i_slopes": [len(i), min(i), max(i)], "iv_max_f2_neg_eth": max(H["iv"])}
    for q in ("ii", "iii"):
        res[f"{q}_pass"] = [sum(x for x, _ in H[q]), len(H[q])]
        o.p(f"   ({q}) pass {sum(x for x, _ in H[q])}/{len(H[q])}; fail: {[c for x, c in H[q] if not x]}")
    o.p(f"   (iv) max f2 neg eth={max(H['iv']):.3e}; rule:", r)
    return res


def extra_es4(by_prob, o):
    """ES4 part of the former es24_extra_stats.py."""
    o.p("== ES4: neg control and search_ok")
    for p in ("f1", "f2", "ET"):
        for c0 in by_prob[p]:
            g = c0.get("neg_control") or {}
            so = [r.get("search_ok") for k in ("mode2", "mode3") for r in c0[k]]
            o.p(f"  {p} eps={c0['eps']} {c0['grid']} th*={c0['th_true']}: neg th={g.get('th')} J={F(g.get('J'))}"
                f" J*={F(g.get('J_true'))} J<=J*:{None if not g else g['J'] <= g['J_true']} search_ok={g.get('search_ok')}"
                f"; mode2/3 search_ok {sum(x is True for x in so)}/{len(so)} (None {sum(x is None for x in so)})")
