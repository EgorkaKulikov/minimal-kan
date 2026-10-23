# -*- coding: utf-8 -*-
"""summarize_ex: EX1 H-EC1-RBF lines (split from ex_sum_lib, files <=5 KB)."""


def ex1_lines(cens):
    """H-EC1-RBF (plan -EX-p2): theta-hat_n cell WIN needs sign p<=0.05; refuted by one decided non-WIN cell."""
    h, L = [c for c in cens if c["role"] == "hyp"], []
    ns = sum(c["outcome_strict"] != c.get("outcome_scan", c["outcome"]) for c in h)
    for c in h:
        if "sign" in c and c["outcome"] == "WIN" and c["sign"]["p"] is None:
            c["outcome"] = "not testable (<5 untied seeds)"                     # A-45 M1, plan p2 L4
        elif "sign" in c and c["outcome"] == "WIN" and c["sign"]["p"] > .05:
            c["outcome"] = "A-4 (sign p=%.3g)" % c["sign"]["p"]
    cnt = {}
    for c in h:
        cnt[c["excl"] or c["outcome"]] = cnt.get(c["excl"] or c["outcome"], 0) + 1
    L.append("## EX1 H-EC1-RBF: hyp cells %d %s; strict!=A-28 %d; dense n %d; sign cells %d" % (
        len(h), cnt, ns,
        sum("dense" in c for c in h), sum("sign" in c for c in h)))
    dec = [c for c in h if not c["excl"] and c["outcome"] != "not_comparable" and not c["outcome"].startswith("not testable")]
    L.append("EX1 verdict: %s" % ("REFUTED" if any(c["outcome"] != "WIN" for c in dec) else "CONFIRMED" if dec
                                  else "not determined"))
    L += ["  %s %s %s N %s/%s -> %s" % (c["target"], c["spec"], c["metric"], c["N_s"], c["N_x"], c["outcome"])
          for c in h if not c["excl"] and c["outcome"] != "WIN"]  # incl. untestable, listed
    return L
