#!/usr/bin/env python3
"""Generator for the T-ML-12L locality addendum, schema p2 (error away from a kink or peak).

Reads the JSON written by T-ML-12/scripts/analyse_region12.py RAW --json OUT (commit c05a1bc, protocol
T-ML-12L-p2): HL {n, pos, neg, p, median_ci, n_cells, n_verification, outcome, abstract_allowed},
cells {target: {status, node, rival, rho, sign, E_phi, E_rival, kind, last_nodes}},
descriptive {"<delta>|<metric>|<all|kink|peak>": {"global"|"local": {base: {n, n_verification, median_ci}}}},
local_wording (frozen p2 sentence). Writes into generated/:
    tml12L_hl.tex    -- HL: ours vs the best global edge per class-C target at the common node, delta = 0.1
    tml12L_local.tex -- descriptive B2/B3 comparison (all, kink, peak) with the frozen p2 wording
    tml12L_sens.tex  -- supplementary: descriptive ratios per base at delta = 0.05, 0.1, 0.2
Outcomes and the wording are copied from the JSON, never recomputed here.
Usage: gen_tml12L.py ANALYSIS_JSON [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_common as G  # noqa: E402

GLOBAL = ("cheb", "fourier", "fourier_per", "rbf")
LOCAL = ("B", "bspl3")
DELTAS = ("0.05", "0.1", "0.2")
KINDS = ("all", "kink", "peak")
# p2 frozen wording for the descriptive cubic-B comparison (M2); anything else is refused
WORDING = ("cubic B-spline edges reach errors of the same order or smaller",
           "cubic B-spline edges are more accurate away from the singularity", "no data")


def _sign(s):
    return "+" if s == 1 else ("$-$" if s == -1 else "0")


def _mci(d):
    mc = (d or {}).get("median_ci")
    return (G.fmt_num(mc[0]), G.fmt_ci(mc[1:])) if mc else ("--", "--")


def hl_table(an):
    hl = an.get("HL")
    if not hl:
        return None
    rows, sub = [], {"kink": [0, 0], "peak": [0, 0]}
    for t, c in sorted(an.get("cells", {}).items()):
        st = c.get("status")
        node = str(c.get("node")) if c.get("node") is not None else "--"
        k = c.get("kind") or "--"
        if st == "ok":
            if k in sub:
                sub[k][0] += int(c["sign"] == 1)
                sub[k][1] += int(c["sign"] != 0)
            rows.append([G.tex_escape(t), k, node, G.fmt_num(c["E_phi"]), G.SHORT.get(c["rival"], c["rival"]),
                         G.fmt_num(c["E_rival"]), G.fmt_num(c["rho"]), _sign(c["sign"])])
        else:
            lab = "verification" if st == "verification" else "no data"
            rows.append([G.tex_escape(t), k, node] + ["--"] * 4 + [lab])
    med, ci = _mci(hl)
    ties = hl.get("n_cells", 0) - hl.get("n", 0)
    head = (rf"{hl.get('n_cells', 0)} targets: {hl.get('pos', 0)} in favour of the minimal-spline edge, "
            rf"{hl.get('neg', 0)} against, {ties} tied; sign test $p={G.fmt_p(hl.get('p'))}$; median ratio "
            rf"{med} (95\,\% CI {ci}); outcome: {G.outcome(hl.get('outcome'))}. Verification targets (both "
            rf"errors below $10^{{-13}}$), not counted: {hl.get('n_verification', 0)}.")
    subs = "; ".join(f"{k}: {v[0]} of {v[1]} in favour" for k, v in sub.items())
    used = {r[4] for r in rows if r[4] != "--"}
    note = (r"Errors are RMSE over test points with $|t-c|>\Delta$, $c$ the location of the kink or peak; medians "
            r"over the seeds that completed; all methods of a target are read at a common parameter count $P$ (the "
            r"largest count computed for ours and for every global edge). Ratio = error of the best global edge "
            rf"/ ours. Subgroups (descriptive): {subs}. " + G.legend(used) + ". " + G.TARGET_CODES + ".")
    return G.table(r"Error away from a kink or a narrow peak (class C), ours against the best global edge, "
                   r"$\Delta=0.1$. " + head, "tab:local", "llrrlrrc",
                   ["Target", "kind", "$P$", "ours", "best global", "its error", "ratio", "sign"], rows,
                   note=note, src_note="analyse_region12.py --json: HL, cells")


def _desc(an, delta, kind, group):
    return an.get("descriptive", {}).get(f"{delta}|rmse|{kind}", {}).get(group, {})


def local_table(an):
    """Descriptive B2/B3 comparison at delta = 0.1 (common node of {ours, B2, B3}); no test (p2, M2/m5)."""
    if not an.get("descriptive"):
        return None
    wording = an.get("local_wording", "no data")
    if wording not in WORDING:                      # only the frozen p2 sentences may be printed
        raise ValueError(f"unexpected local_wording: {wording!r}")
    rows = []
    for k in KINDS:
        loc = _desc(an, "0.1", k, "local")
        for b in LOCAL:
            d = loc.get(b)
            if not d:
                continue
            med, ci = _mci(d)
            rows.append([k, G.SHORT[b], str(d.get("n", 0)), med, ci, str(d.get("n_verification", 0))])
    if not rows:
        return None
    b3 = _desc(an, "0.1", "all", "local").get("bspl3")
    med, ci = _mci(b3)
    printed = wording.replace("singularity", "local feature")   # supervisor 2026-10-23: same meaning
    sentence = printed if wording == "no data" else f"{printed} (median ratio B3/ours = {med} [CI {ci}])"
    note = (r"Descriptive, no test: ratio = error of the B-spline edge / ours away from the local feature "
            r"($|t-c|>\Delta$, $\Delta=0.1$), each target read at a common parameter count of ours, B2 and B3; verification targets "
            r"(both errors below $10^{-13}$) counted separately. Locality of the error is shared by all local "
            r"bases: " + sentence + ".")
    return G.table(r"Error away from the local feature: B-spline edges against ours (descriptive), $\Delta=0.1$.",
                   "tab:local-bases", "llrrlr",
                   ["Targets", "Base", "$n$", "median ratio", r"95\,\% CI", "verif."], rows,
                   note=note, src_note="analyse_region12.py --json: descriptive['0.1|rmse|*']['local'], "
                                       "local_wording")


def sens_table(an):
    """Supplementary: descriptive ratios per base at delta = 0.05, 0.1, 0.2 (all class-C targets)."""
    rows = []
    for dl in DELTAS:
        for grp, bases in (("global", GLOBAL), ("local", LOCAL)):
            g = _desc(an, dl, "all", grp)
            for b in bases:
                d = g.get(b)
                if not d:
                    continue
                med, ci = _mci(d)
                rows.append([f"${dl}$", G.SHORT[b], str(d.get("n", 0)), med, ci])
    used = {r[1] for r in rows}
    if not rows:
        return None
    note = (r"Sensitivity to the radius $\Delta$ of the excluded neighbourhood (descriptive; $\Delta=0.1$ is "
            r"the declared value). Ratio = error of the base / ours, each group at its own common parameter count. "
            + G.legend(used) + ".")
    return G.table(r"Error away from the local feature for $\Delta = 0.05, 0.1, 0.2$ (all class-C targets).",
                   "tab:local-sens", "llrrl", [r"$\Delta$", "Base", "$n$", "median ratio", r"95\,\% CI"], rows,
                   note=note, src_note="analyse_region12.py --json: descriptive['*|rmse|all']")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis")
    ap.add_argument("--out", default=G.DEFAULT_OUT)
    a = ap.parse_args(argv)
    an = json.load(open(a.analysis))
    written = []
    for name, fn in (("tml12L_hl.tex", hl_table), ("tml12L_local.tex", local_table),
                     ("tml12L_sens.tex", sens_table)):
        t = fn(an)
        if t:
            written.append(G.write(a.out, name, t, __file__))
    for w in written:
        print("wrote", w)
    return written


if __name__ == "__main__":
    main()
