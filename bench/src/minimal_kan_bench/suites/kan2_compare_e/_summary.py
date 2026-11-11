"""EC2 summary (port of former experiments/kan2/scripts/summarize_ec2.py, frozen plan experiment-plan-EC-p2.md
section 2; A-4, A-11, A-17, A-26, A-29, A-31): text of raw/EC2-summary.txt, byte for byte, plus verdicts.

``D``: {(cfg, variant): part dict in the former raw format}, ordered as the former sorted glob of
raw/EC2-*.json; ``T``: {cfg: stored EC2t timing dict} -- timings are read, never recomputed here.
"""
from __future__ import annotations

import math
import statistics as st

CF = ["f2e2", "ET15", "EP27", "P1k2", "P2m2"]


def g(x):
    return "%.3g" % x


def ORA(c, v):
    return v == "spec" or (v == "spec_hat" and c in ("ET15", "EP27"))


def qs(x):
    q = st.quantiles(x, n=4)
    return "%s[%s,%s]" % (g(st.median(x)), g(q[0]), g(q[2]))


def sign(a, b):
    lo = sum(x < y for x, y in zip(a, b))
    hi = sum(x > y for x, y in zip(a, b))
    n, k = lo + hi, min(lo, hi)
    return lo, hi, (min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0)


def _integrity(D, T, w):
    w("== integrity")
    bad = []
    for (c, v), d in sorted(D.items()):
        rs = d["records"]
        L = 3 if d["arch"] == "[1,1]" else 10
        if not (len(rs) == L and [r["seed"] for r in rs] == list(range(1, L + 1)) and not d["partial"]
                and all(math.isfinite(r["E"]) and r["status"] == "ok" for r in rs)
                and all(len(r["checkpoints"]) == 85 and r["checkpoints"][59][:2] == ["adam", 3000]
                        and r["checkpoints"][-1][:2] == ["lbfgs", 25] for r in rs)):
            bad.append(c + "_" + v)
    nf = sum(r["fail"] for d in D.values() for r in d["records"])
    nr = sum(len(d["records"]) for d in D.values())
    w("parts %d (plan 45), timing parts %d (plan 5), defective %s" % (len(D), len(T), bad or "none"))
    w("seeds 1-3 [1,1], 1-10 [2,R,1]; non-finite E 0; budget Adam 3000 + LBFGS 25 in every record")
    w("failures (A-17: E>=0.5 or non-finite): %d/%d records" % (nf, nr))
    w("git HEAD %s; timing others_after %s; timing torch threads %s" % (
        sorted({d["head_short"] for d in D.values()}),
        sorted({str(T[c]["other_processes_after"]) for c in CF}), sorted({T[c]["torch_num_threads"] for c in CF})))
    return bad, nf, nr


def _cells(D, T, w):
    for c in CF:
        b = D[(c, "B")]
        tb = T[c]["results"]["B"]
        w("== %s %s tau=%s" % (c, b["arch"], g(b["tau"])))
        w("var npar fail E_med spread S_tol(reached; med A/L) t_tol_med,s | Adam step ms med[q1,q3] /B | "
          "LBFGS eval ms /B")
        for v in [x for (cc, x) in D if cc == c]:
            d = D[(c, v)]
            s, rs = d["summary"], d["records"]
            rr = [r for r in rs if r["reached"]]
            tr = T[c]["results"][v]
            ev = [a / max(k, 1) for a, k in zip(tr["t_lbfgs"], tr["func_evals"])]
            S = "%d/%d" % (len(rr), len(rs)) + (" A%d/L%d" % (st.median(r["s_adam"] for r in rr),
                                                              st.median(r["k_lbfgs"] for r in rr))
                                                if rr else " unreachable")
            tt = tr["t_tol"]["median"]
            w("%s%s %d %d/%d %s %s %s %s | %s %.2f | %s %.2f" % (
                v, "*" if ORA(c, v) else "", rs[0]["n_params"], sum(r["fail"] for r in rs), len(rs),
                g(s["E_median"]), g(s["spread_maxmin"]), S, "-" if tt is None else g(tt),
                qs([1e3 * x for x in tr["t_adam"]]), tr["med_t_adam"] / tb["med_t_adam"], qs([1e3 * x for x in ev]),
                tr["med_t_eval"] / tb["med_t_eval"]))
    w("(* = control: theta* oracle, theta-hat on ET/EP; spread = max/max(min,1e-13))")


def _h_ec2a(T, w):
    w("== H-EC2a: spec/B Adam-step median ratio <=1.10 in every [2,R,1] cell")
    ref, cells = False, {}
    for c in ("P1k2", "P2m2"):
        h = T[c]["H_EC2a"]
        ref |= h["ratio_adam"] > 1.10
        cells[c] = dict(ratio_adam=h["ratio_adam"], ratio_lbfgs_eval=h["ratio_lbfgs_eval"])
        w("%s ratio_adam %.3f ratio_lbfgs_eval %.3f" % (c, h["ratio_adam"], h["ratio_lbfgs_eval"]))
    verdict = "REFUTED" if ref else "not refuted"
    w("H-EC2a: %s" % verdict)
    return dict(verdict=verdict, cells=cells, source="stored EC2t timing (not recomputed)")


def _h_ec2b(D, w):
    w("== H-EC2b: nodal (theta, interp) vs coef (B), [2,R,1]; A-4 on medians E_B/E_nodal; sign test by seed")
    out = {}
    for c in ("P1k2", "P2m2"):
        bE = [r["E"] for r in D[(c, "B")]["records"]]
        bF = sum(r["fail"] for r in D[(c, "B")]["records"])
        for v in ("theta", "interp"):
            e = [r["E"] for r in D[(c, v)]["records"]]
            f = sum(r["fail"] for r in D[(c, v)]["records"])
            q = st.median(bE) / st.median(e)
            lo, hi, p = sign(e, bE)
            fo = "uninformative" if f == bF == 0 else ("not higher" if f <= bF else "HIGHER")
            oc = "WIN" if q >= 2 else "LOSS" if q <= .5 else "PARITY"
            out["%s %s" % (c, v)] = dict(fail=f, fail_B=bF, failures=fo, med=st.median(e), med_B=st.median(bE),
                                         ratio=q, outcome=oc, nodal_better=lo, nodal_worse=hi, p=p)
            w("%s %s: fail %d/10 vs B %d/10 -> %s; med %s vs B %s, ratio %.3f -> %s; nodal<B %d, >B %d, p=%.3g" % (
                c, v, f, bF, fo, g(st.median(e)), g(st.median(bE)), q, oc, lo, hi, p))
    return out


def _controls(D, w):
    w("== controls (no verdicts)")
    ctl = {}
    for c in ("P1k2", "P2m2"):
        a = sum(r["reached"] for r in D[(c, "spec")]["records"])
        b = sum(r["reached"] for r in D[(c, "B")]["records"])
        ctl[c] = dict(spec_reached=a, B_reached=b)
        w("%s tau-control: spec reaches tau %d/10, B %d/10 (plan forecast spec>=5, B<=4)" % (c, a, b))
    for c in ("f2e2", "ET15", "EP27"):
        w("%s theta-hat %s; tau_src %s" % (c, [g(x) for x in D[(c, "spec_hat")]["theta"]],
                                           {k: g(x) for k, x in D[(c, "B")]["tau_src"].items()}))
    w("== cells where tau unreachable")
    for c in CF:
        al = [v for (cc, v) in D if cc == c and any(r["reached"] for r in D[(c, v)]["records"])]
        w("%s reached by %s; by non-control %s" % (c, al or "none", [v for v in al if not ORA(c, v)] or "none"))
    w("== theta-nodal params: [1,1] %d vs dim %d; [2,R,1] %d vs dim %d" % (
        D[("f2e2", "theta")]["records"][0]["n_params"], D[("f2e2", "B")]["records"][0]["n_params"],
        D[("P1k2", "theta")]["records"][0]["n_params"], D[("P1k2", "B")]["records"][0]["n_params"]))
    return ctl


def summarise(D, T):
    O = []
    w = O.append
    bad, nf, nr = _integrity(D, T, w)
    _cells(D, T, w)
    a = _h_ec2a(T, w)
    b = _h_ec2b(D, w)
    ctl = _controls(D, w)
    return "\n".join(O) + "\n", {"H-EC2a": a, "H-EC2b": b, "controls": ctl, "defective": bad,
                                 "failures": nf, "n_records": nr}
