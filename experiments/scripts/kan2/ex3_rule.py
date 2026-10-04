# -*- coding: utf-8 -*-
"""EX3 rule H-EC3y (plan -EX-p6, A-43, A-46), split from ex3_extended.py: cell status under a filter (E<=1e-3 'ok3' main,
A-46; E<=1e-2 'ok' descriptive), verdict over testable cells."""
from ex3_ext_lib import FAM, TH, alien
UNT, DSC = "not testable (<5 successful)", "descriptive (B)"


def cell(key, rs, flag, q3):
    s = [c for c in rs if c[flag]]
    n = len(s)
    u = dict(n=len(rs), n_ok=n, txt="")
    if n:
        mx, tx = q3([c["Dext"] for c in s])
        md, td = q3([c["D"] for c in s])
        Ss = sorted({c["S"] for c in s})
        rat = min(alien(FAM[key[0]][k]) for k in Ss) / mx                 # A-43 (c): min over S* met
        u.update(Dext=mx, D=md, S={k: sum(c["S"] == k for c in s) for k in Ss}, ratio=rat,
                 txt=f" D^ext {tx}; D {td}; S* {dict((k, sum(c['S'] == k for c in s)) for k in Ss)}; ratio {rat:.1f}")
    if key[2] == "B":
        st = DSC
    elif n < 5:
        st = UNT
    elif u["Dext"] > TH:
        st = "REFUTES"
    elif u["Dext"] <= u["D"] / 3:
        st = "supports" if u["ratio"] >= 10 else "not informative (iii)"
    else:
        st = "not determined (between thresholds, A-43 a)"
    u["status"] = st
    return u


NOTE = "descriptive: filter noise level indistinguishable from theta_D (A-46)"


def combine(a, b, dext=None):
    """A-46: final status = status at E<=1e-3 (b; <5 such seeds -> not testable); status at E<=1e-2 (a) only descriptive:
    exact structures with edge noise at network E~1e-2 reach D^ext 2.0e-2 > theta_D (raw/probe/EX3-filter-calib.txt L2-L5)."""
    return b


def verdict(summ):
    ut = [k for k, u in summ.items() if u["status_final"] == UNT]
    st = [u["status_final"] for u in summ.values() if u["status_final"] not in (DSC, UNT)]
    H = ("REFUTED" if "REFUTES" in st else "CONFIRMED" if len(st) >= 2 and set(st) == {"supports"}
         else "not confirmed, not refuted")
    return H, ut, len(st)
