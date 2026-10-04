"""EC1 forecast (plan -p4 §6) from the probe raw/probe/EC1-probe.json, before freezing.
E ~ kappa h^3 ||Lf||/||f|| (test grid), L = D^3+c2 D^2+c1 D annihilates V_phi (B: D^3);
N = n+2, n = ceil(((b-a)^3 kappa R/tau)^{1/3}), up to scan level; kappa = probe median (L=128).
Rerun (A-28): the p4 §6 table is replaced in place; FORECAST CHANGED/UNCHANGED."""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ec1_common as G                                   # noqa: E402
S = Path(__file__).resolve().parent
PJ, PLAN = _P.RAW / "probe/EC1-probe.json", _P.PLANS / "experiment-plan-EC-p4.md"
HYP = ["f2:0.01", "f2:0.001", "ET:0.5,3", "ET:1,5", "EP:2,7", "TE:20", "es3b", "es3a:0.01", "es3c", "es3d"]   # ES3: m5-r3, outside H-EC1
DL = {"spec": 0., "spec+0.05": .05, "spec-0.05": -.05}


import ec1_util as U                                     # noqa: E402  size split (<=5 KB)
R = lambda ts, T, s: U.R(ts, T, s, G.grids_for(T)[1])
fc = lambda T, Rv, k, tau, off=2: U.fc(T, Rv, k, tau, G.LEVELS, off)
fm = U.fm

pj, kap, val = json.loads(PJ.read_text()), [], []
for p in pj["pairs"]:
    if p["par"] in ("B", *DL):
        T = G.target(p["target"])
        Rv, r = R(p["target"], T, DL.get(p["par"])), next(x for x in p["records"] if x["L"] == 128)
        if r["E"] > 1e-11 and Rv > 1e-6:
            kap.append(r["E"] * r["n"] ** 3 / ((T["b"] - T["a"]) ** 3 * Rv))
            val.append((p, T, Rv))
km = float(np.median(kap))
print("kappa median %.3g range [%.3g, %.3g] over %d probe cells" % (km, min(kap), max(kap), len(kap)))
for p, T, Rv in val:
    print("check %-9s %-9s R=%.3g " % (p["target"], p["par"], Rv) + " ".join(
        "tau=%g N_tol=%s fc=%s" % (t, fm(p["summary"]["E@%g" % t]["N_tol"]), fm(fc(T, Rv, km, t)))
        for t in (1e-4, 1e-6)))
for p in pj["pairs"]:
    if p["par"] == "CHEB" and p["target"] == "ET:0.7,4":
        print("CHEB ET:0.7,4 (N, E, cond, rank_def):", [(r["N"], "%.1e" % r["E"], "%.0e" % r["cond"],
                                                         r["rank_def"]) for r in p["records"]][::3])
hat = {p["target"].split(":")[0]: p for p in pj["pairs"] if p["par"] == "spec_hat_n"}   # A-29 (a)
sn = abs(next(r["th"][0] for r in hat["f2"]["records"] if r["L"] == 128) / G.target("f2:0.03")["th"][0] - 1)
rbf = all(p["summary"]["E@%g" % t]["forced_unreached"] or p["summary"]["E@%g" % t]["N_tol"] is None
          for p in pj["pairs"] if p["par"] == "RBF" for t in (1e-4, 1e-6))   # M1-r4: ceiling = not reached
raw = lambda T, Rv, tau: max(3, math.ceil(((T["b"] - T["a"]) ** 3 * km * Rv / tau) ** (1 / 3))) + 2
print("noisy theta-hat: f2 probe relative deviation %.3g; RBF forced_unreached at all probe targets: %s" % (sn, rbf))
O = {"WIN": "WIN", "A-4": "A-4", "not_comparable": "н/с"}
rows = ["| цель | τ | B | δ=+0.05 | δ=−0.05 | θ̂ (f2) / θ̂ₙ | RBF | θ* | против B (δ+/δ−/θ̂) | против RBF |",
        "|" + "---|" * 10]
for ts in HYP:
    T, k = G.target(ts), ts.split(":")[0]
    Rs = [R(ts, T, s) for s in (None, .05, -.05, 0.)]
    noh = ts == "ET:0.5,3" or k.startswith("es3")
    if k.startswith("es3"):
        print("check R(theta*) %s = %.2g (annihilator of V_phi*)" % (ts, Rs[3]))
    for tau in (1e-4, 1e-6):
        NB, Np, Nm, N0 = (fc(T, x, km, tau) for x in Rs)
        Nh = None if noh else (hat[k]["summary"]["E@%g" % tau]["N_tol"] if k in ("ET", "EP") else
                               fc(T, R(ts, T, sn if k == "TE" else 0.), km, tau, 2 + len(T["th"])))
        oc = []
        for i, (v, Rv) in enumerate(((Np, Rs[1]), (Nm, Rs[2]), (Nh, None))):
            o = "—" if i == 2 and noh else O[G.censor(v, NB)]
            if Rv is not None and v and NB and 1.5 <= NB / v <= 2.5:     # A-29 (d): dense n
                o += " (плотн.→%s)" % O[G.censor(raw(T, Rv, tau), raw(T, Rs[0], tau))]
            oc.append(o)
        rows.append("| %s | %g | %s | %s | %s | %s | >256 | %s | %s | %s |" % (
            ts, tau, fm(NB), fm(Np), fm(Nm), "—" if noh else fm(Nh), fm(N0), "/".join(oc),
            "потолок" if rbf else "/".join(O[G.censor(v, None)] for v in (Np, Nm, Nh))))
note = ("\nПрогноз (не результат), `scripts/ec1_forecast.py` по пробе `raw/probe/EC1-probe.json` (f2 ε=3e-2, "
        "ET(0.7,4), EP(1.5,5); ветка θ̂ₙ — 1 зерно данных): E≈κh³‖Lf‖/‖f‖, L — аннулятор V_φ (B: D³), κ=%.3g — "
        "медиана %d клеток пробы (разброс %.2g–%.2g); N — вверх до уровня скана; >256 — недостижимо до N_max. "
        "θ̂ (f2, без шума) — формула при θ*, N=n+2+dim θ. θ̂ₙ (σ=0.01, A-29 (а)): ET, EP — N_tol ветки θ̂ₙ пробы "
        "того же семейства; TE — формула при относительном отклонении θ̂ₙ пробы f2 (%.2g). «—»: θ̂ только контроль "
        "(ET(0.5,3)) или не оценивается (ES3, A-28 (б)). RBF: не достиг τ (или `forced_unreached`) во всех клетках пробы: %s ⇒ «потолок» "
        "(A-29 (б)), в H-EC1 не входит. «(плотн.→X)»: отношение уровней B/спец. в [1.5, 2.5], X — исход по "
        "непрерывному n (A-29 (д)). A-4 — WIN по цензуре не выполнен (PARITY/LOSS опровергает H-EC1); н/с — не "
        "сравнимо. ES3 — вне H-EC1, исходы справочно. f2 при ε≤1e-2: асимптотика h³ при N≤256 не наступает — "
        "прогноз грубый." % (km, len(kap), min(kap), max(kap), sn,
                             "у всех целей при τ∈{1e-4,1e-6}" if rbf else "не у всех целей"))
tx, old, blk = PLAN.read_text(), "\n\n## 7. Объём", "\n".join(rows) + "\n" + note
assert tx.count(old) == 1
if rows[0] in tx:                       # rerun (A-28): replace the table in place, report change
    i, j = tx.index(rows[0]), tx.index(old)
    print("FORECAST", "UNCHANGED" if tx[i:j] == blk else "CHANGED")
    tx = tx[:i] + blk + tx[j:]
else:
    tx = tx.replace(old, "\n\n" + blk + old)
if tx != PLAN.read_text():
    PLAN.write_text(tx)
print("\n".join(rows))
nh = [sum(p["wall"] for p in pj["pairs"] if p["target"] == t and not p["par"].startswith("spec_hat"))
      for t in {p["target"] for p in pj["pairs"]}]
h = {p["target"].split(":")[0]: p["wall"] for p in pj["pairs"] if p["par"] == "spec_hat"}
cm = max(r["t"] for p in pj["pairs"] if not p["par"].startswith("spec_hat") for r in p["records"])
A30 = _P.RAW / "probe/EC1-probe-A30.json"   # A-30: one theta-hat search per data seed; per-seed time from it
hn = max(p["wall"] / len({r["seed"] for r in p["records"]})
         for p in (json.loads(A30.read_text())["pairs"] if A30.exists() else hat.values()))
est = 10 * max(nh) + 3 * h["f2"] + 4 * max(h["ET"], h["EP"]) + 3 * 5 * hn + 18 * 4
print("TIME (NT=2): cell max %.2fs (non-hat), spec_hat pair %s s, spec_hat_n per seed %.1fs; non-hat per target "
      "<= %.1fs; EC1 est CPU %.0fs (17 parts + 3 hatn parts x 5 seeds, A-29, + merge; largest part %.0fs <= 420)"
      % (cm, {k: round(v, 1) for k, v in h.items()}, hn, max(nh), est, max(max(h.values()), 5 * hn) + 5))
