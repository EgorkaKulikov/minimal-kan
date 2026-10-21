#!/usr/bin/env python3
"""Generator for the T-ML-12L locality addendum (error away from a kink or peak).

Reads the JSON written by T-ML-12/scripts/analyse_region12.py RAW --json OUT (commit 214c01c; keys:
HL {n, pos, neg, p, median_ci, outcome}, cells {target: {status, rival, rho, sign, E_phi, E_rival,
P_phi, P_rival}}, descriptive {"<delta>|<metric>": {base: {n, median_ci}}}, additive {a2|a3: cells}).
Writes generated/tml12L_local.tex: HL verdict, per-target errors away from the singularity (delta = 0.1),
and the descriptive ratios to every base incl. the local B-spline edges (stated as shared locality).
Outcomes are copied from the JSON.
Usage: gen_tml12L.py ANALYSIS_JSON [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_common as G  # noqa: E402

BASES = ("B", "bspl3", "cheb", "fourier", "fourier_per", "rbf")


def local_table(an):
    hl = an.get("HL")
    if not hl:
        return None
    rows = []
    for t, c in sorted(an.get("cells", {}).items()):
        if c.get("status") != "ok":
            rows.append([G.tex_escape(t), "--", "--", "--", "--", "no data"])
            continue
        rows.append([G.tex_escape(t), G.fmt_num(c["E_phi"]), G.SHORT.get(c["rival"], c["rival"]),
                     G.fmt_num(c["E_rival"]), G.fmt_num(c["rho"]), "+" if c["sign"] == 1 else ("$-$" if c["sign"] == -1 else "0")])
    ci = hl.get("median_ci")
    head = (rf"HL (minimal-spline edge against the best global edge, $\delta=0.1$): "
            rf"{hl.get('pos', 0)} of {hl.get('n', 0)} targets in favour, $p={G.fmt_p(hl.get('p'))}$, "
            rf"median ratio {G.fmt_num(ci[0]) if ci else '--'} "
            rf"(95\,\% CI {G.fmt_ci(ci[1:]) if ci else '--'}); outcome: {G.outcome(hl.get('outcome'))}.")
    desc = an.get("descriptive", {}).get("0.1|rmse", {})
    drows = []
    for b in BASES:
        d = desc.get(b)
        if not d:
            continue
        mc = d.get("median_ci")
        drows.append([G.SHORT[b], str(d.get("n", 0)), G.fmt_num(mc[0]) if mc else "--",
                      G.fmt_ci(mc[1:]) if mc else "--"])
    note = (r"Errors are RMSE over test points with $|x-c|>\delta$, $c$ the location of the kink or peak, "
            r"at the largest computed parameter count; medians over ten seeds. The lower table gives the "
            r"ratio (base / ours) for every base; for the B-spline edges it is descriptive, since locality "
            r"of the error is a property of every local basis.")
    t1 = G.table(r"Error away from a kink or a narrow peak (class C), $\delta=0.1$. " + head, "tab:local",
                 "lrlrrc", ["Target", "ours", "best global", "its error", "ratio", "sign"], rows,
                 note=G.SHORT_LEGEND + ".",
                 src_note="analyse_region12.py --json: HL, cells")
    t2 = G.table(r"Ratio of the error away from the singularity (base / ours), $\delta=0.1$, by base.",
                 "tab:local-bases", "lrrl", ["Base", "$n$", "median ratio", r"95\,\% CI"], drows, note=note,
                 src_note="analyse_region12.py --json: descriptive['0.1|rmse']")
    return t1 + "\n" + t2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis")
    ap.add_argument("--out", default=G.DEFAULT_OUT)
    a = ap.parse_args(argv)
    an = json.load(open(a.analysis))
    t = local_table(an)
    written = [G.write(a.out, "tml12L_local.tex", t, __file__)] if t else []
    for w in written:
        print("wrote", w)
    return written


if __name__ == "__main__":
    main()
