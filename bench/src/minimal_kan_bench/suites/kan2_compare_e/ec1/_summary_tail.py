"""Second half of EC1-summary.txt (former summarize_ec1.py lines 71-102): derivatives, controls, e_theta."""
from __future__ import annotations

from collections import Counter as C

from ._pair import SEEDS


def fm(N):
    return ">256" if N is None else str(N)


VA = ["B", "spec", "spec+0.05", "spec-0.05", "spec_hat", "spec_hat_n", "CB3", "CHEB", "RBF", "FOURIER"]


def tail(w, P, pr, ix, TS, EK, NT, cens):
    w("== derivatives N_tol (A-28): " + " ".join(VA))
    for t in TS:
        for k in (k for k in ix[(t, "B")] if k[:3] == "E_d"):
            w("%-9s %-11s %s" % (t, k, " ".join("%5s" % NT(t, x, k) for x in VA)))
    dc = C((e["metric"].split("@")[0], e["X"], e["outcome"]) for e in cens if e["metric"][:3] == "E_d"
           and e["spec"] in ("spec+0.05", "spec-0.05") and e["X"] in ("B", "RBF") and e["target"][:3] != "es3")
    w("deriv outcomes d=+-0.05 (f2,ET,EP,TE; all tau'): %s" % sorted(dc.items()))
    w("== controls (no verdicts); E taus " + " ".join(k[2:] for k in EK))
    nm = lambda t, x: min(r["N"] for r in pr[(t, x)]["records"] if not r["aux"])  # noqa: E731
    for t in TS:
        w("theta* %-9s N_min %d: %s" % (t, nm(t, "spec"), " ".join(NT(t, "spec", k) for k in EK)))
    for t in (t for t in TS if (t, "spec_hat") in pr and t[:2] != "f2"):
        w("theta-hat noiseless %-9s N_min+dim %d: %s" % (t, nm(t, "spec_hat"), " ".join(NT(t, "spec_hat", k) for k in EK)))
    for t in TS:
        w("FOURIER %-9s %s | min E %.1e" % (t, " ".join(NT(t, "FOURIER", k) for k in EK), min(
            r["E"] for r in pr[(t, "FOURIER")]["records"])))
    for t in (t for t in TS if t[:3] == "es3"):
        w("ES3 %-9s B spec d+ d- CB3 CHEB RBF @1e-4 | @1e-6: %s | %s" % (t, *(" ".join(
            NT(t, x, k) for x in ("B", "spec", "spec+0.05", "spec-0.05", "CB3", "CHEB", "RBF")) for k in EK[1:3])))
    w("== theta-hat e_theta = max|th/th*-1| (A-30: one search per data seed at n=4)")
    for p in (p for p in P if p["par"][:8] == "spec_hat" and p["target"][:3] != "es3"):
        t, rs = p["target"], [r for r in p["records"] if not r["aux"]]
        t0 = [float(x) for x in t.split(":")[1].split(",")]
        t0 = [1 / t0[0]] if t[:2] == "f2" else t0
        for z in sorted({r.get("seed") for r in rs}, key=str):
            th = {tuple(r["th"]) for r in rs if r.get("seed") == z}
            e = [max(abs(a / b - 1) for a, b in zip(q, t0)) for q in th]
            ps = "" if z is None else " N_tol E@1e-4/1e-6 %s/%s" % tuple(fm(
                p["summary"][k]["per_seed"][SEEDS.index(z)]) for k in EK[1:3])
            w("%-10s %-9s seed %s: #th %d e_theta %.1e..%.1e th %s%s" % (
                p["par"], t, z, len(th), min(e), max(e), [round(a, 4) for a in min(th)], ps))
