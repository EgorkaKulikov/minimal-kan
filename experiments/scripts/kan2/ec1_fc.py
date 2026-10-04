"""p4 §6 helpers for ec1_forecast.py (size split): noisy-branch table (A-29 (a)), ES3 table (control)."""
import ec1_common as G
import ec1_rules as Q
import ec1_util as U

O = {"WIN": "WIN", "A-4": "A-4", "not_comparable": "н/с"}
FAMP = {"f2": "f2:0.03", "ET": "ET:0.7,4", "EP": "EP:1.5,5", "TE": "EP:1.5,5"}   # probe family; TE: EP ([0,1])


def noisy_rows(SM):
    rows = ["| цель (проба семейства) | τ | B σ | θ̂ σ | RBF σ | против B | против RBF |", "|" + "---|" * 7]
    for ts in ("ET:1,5", "EP:2,7", "TE:20"):
        pf = FAMP[ts.split(":")[0]]
        for tau in (1e-2, 1e-4, 1e-6):
            k = "E@%g" % tau
            g = [SM.get((pf, n), {}).get(k) for n in ("B_s01", "spec_hat_s01", "RBF_s01")]
            if None in g:
                rows.append("| %s (%s) | %g | н/д | н/д | н/д | н/д | н/д |" % (ts, pf, tau))
                continue
            cs = [Q.status(pf, "spec_hat_s01", X, k, g[1], gx, G.censor) for X, gx in (("B_s01", g[0]), ("RBF_s01", g[2]))]
            rows.append("| %s (%s) | %g | %s | %s | %s | %s | %s |" % (
                ts, pf, tau, *(U.fm(x["N_tol"]) for x in g),
                *(O[c["outcome"]] if c["status"] == "in" else "`%s`" % c["status"] for c in cs)))
    return rows


def es3_rows(R, km):
    rows = ["| цель ES3 | τ | B | δ=+0.05 | δ=−0.05 | θ* | против B (δ+/δ−) |", "|" + "---|" * 7]
    for ts in ("es3a:0.01", "es3b", "es3c", "es3d"):
        T = G.target(ts)
        Rs = [R(ts, T, s) for s in (None, .05, -.05, 0.)]
        for tau in (1e-4, 1e-6):
            NB, Np, Nm, N0 = (U.fc(T, x, km, tau, G.LEVELS) for x in Rs)
            rows.append("| %s | %g | %s | %s | %s | %s | %s (контроль) |" % (
                ts, tau, *map(U.fm, (NB, Np, Nm, N0)), "/".join(O[G.censor(v, NB)] for v in (Np, Nm))))
    return rows
