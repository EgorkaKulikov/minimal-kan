"""EC1 summary (plan -EC.md §1, p4 §6): integrity; H-EC1 by ec1_dense.classify/report on the cache
(dense n from cached records only); forecast vs fact; derivatives; controls; e_theta of theta-hat."""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import json, math, re, sys
from collections import Counter as C
from pathlib import Path
S = Path(__file__).resolve().parent
X = S.parent
sys.path[:0] = [str(S), str(_P.SRC)]
import ec1_dense as D  # noqa: E402
from ec1_util import censor  # noqa: E402
d = json.loads((_P.RAW / "EC1-all.json").read_text())
P, LV = d["pairs"], d["params"]["levels"]
pr = {(p["target"], p["par"]): p for p in P}
ix = {k: p["summary"] for k, p in pr.items()}
TS = list(dict.fromkeys(p["target"] for p in P))
o = []
w = o.append
fm = lambda N: ">256" if N is None else str(N)
NT = lambda t, v, k, f="N_tol": fm(ix[(t, v)][k][f]) if (t, v) in ix else "."
EK = [k for k in ix[(TS[0], "B")] if k[:2] == "E@"]
O = {"WIN": "WIN", "A-4": "A-4", "not_comparable": "н/с"}
R = [r for p in P for r in p["records"] + list(p.get("dense_n", {}).values())]
v = [float(r.get(k, "nan")) for r in R for k in ("E", "E_d1", "E_d2")]
w("== integrity: pairs %d %s; records %d (scan+aux+dense); errors %d; NaN %d; inf %d; partial %s; censor %d" % (
    len(P), dict(C(p["par"] for p in P)), len(R), sum("error" in r for r in R), sum(map(math.isnan, v)),
    sum(map(math.isinf, v)), d["stamp"]["partial"], len(d["censor"])))
try:
    cens = D.classify(ix, lambda t, s, M, z: pr[(t, s)]["dense_n"]["%d:%s" % (M, z)], LV, censor)
    same = json.loads(json.dumps(cens, default=float)) == d["censor"]
except KeyError as ex:
    cens, same = d["censor"], "uncached %s; stored used" % ex
w("classify(cache) == stored censor: %s" % same)
w(D.report(cens))
cl = lambda t, s, x, k: next((e for e in cens if (e["target"], e["spec"], e["X"], e["metric"]) == (t, s, x, k)), {})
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
pat = re.compile(r"(WIN|A-4|н/с|—)(?: \(плотн\.→(WIN|A-4|н/с)\))?")
for c in ([s.strip() for s in ln.strip().strip("|").split("|")] for ln in
          (_P.PLANS / "experiment-plan-EC-p4.md").read_text().splitlines()):
    if len(c) != 10 or (c[0], "B") not in pr:
        continue
    t, k = c[0], "E@" + c[1]
    sd = ["B", "spec+0.05", "spec-0.05", "spec_hat" if t[:2] == "f2" else "spec_hat_n", "RBF"]
    vs = []
    for (fs, fd), s in zip(pat.findall(c[8]), sd[1:4]):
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
VA = ["B", "spec", "spec+0.05", "spec-0.05", "spec_hat", "spec_hat_n", "CB3", "CHEB", "RBF", "FOURIER"]
w("== derivatives N_tol (A-28): " + " ".join(VA))
for t in TS:
    for k in (k for k in ix[(t, "B")] if k[:3] == "E_d"):
        w("%-9s %-11s %s" % (t, k, " ".join("%5s" % NT(t, x, k) for x in VA)))
dc = C((e["metric"].split("@")[0], e["X"], e["outcome"]) for e in cens if e["metric"][:3] == "E_d"
       and e["spec"] in ("spec+0.05", "spec-0.05") and e["X"] in ("B", "RBF") and e["target"][:3] != "es3")
w("deriv outcomes d=+-0.05 (f2,ET,EP,TE; all tau'): %s" % sorted(dc.items()))
w("== controls (no verdicts); E taus " + " ".join(k[2:] for k in EK))
nm = lambda t, x: min(r["N"] for r in pr[(t, x)]["records"] if not r["aux"])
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
            p["summary"][k]["per_seed"][D.SEEDS.index(z)]) for k in EK[1:3])
        w("%-10s %-9s seed %s: #th %d e_theta %.1e..%.1e th %s%s" % (
            p["par"], t, z, len(th), min(e), max(e), [round(a, 4) for a in min(th)], ps))
(_P.RAW / "EC1-summary.txt").write_text("\n".join(o) + "\n")
print("\n".join(o))
