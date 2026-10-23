"""Diagnostic (declared after the main run, NOT part of the A2 rule): why ms_free loses to AR on S1.
Compares, at the ms-selected space, (a) last-piece continuation (as in the main run) with
(b) a global 3-parameter LSQ fit of span{1,rho,sigma} on the whole training window, and
(c) an oracle: the true space (true mu, true omega) with global 3-parameter fit."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import a2core as C
R = json.load(open(os.path.join(HERE, "raw", "A2_S1.json")))["records"]
x = np.linspace(0.0, C.T, C.N); dt = C.T / (C.N - 1)
out = []
for r in R:
    if r["method"] != "ms_free" or r["series"] != "S1":
        continue
    sigma, H, seed = r["sigma"], r["H"], r["seed"]
    rng = np.random.default_rng(10_000 + seed); ph = rng.uniform(0, 2 * np.pi, 2)
    y = C.signal("S1", x, ph) + sigma * np.random.default_rng(20_000 + seed).standard_normal(C.N)
    th = C.T + dt * np.arange(1, int(round(H / dt)) + 1)
    yt = C.signal("S1", th, ph)
    sh = r["shape"]
    Q = C.piece("ms", sh, x - C.T); cg = np.linalg.lstsq(Q, y, rcond=None)[0]
    eg = C.rmse(C.piece("ms", sh, th - C.T) @ cg - yt)
    tr = {"family": "ET", "mu": 1.3, "gamma": C.OM["S1"]}
    Qo = C.piece("ms", tr, x - C.T); co = np.linalg.lstsq(Qo, y, rcond=None)[0]
    eo = C.rmse(C.piece("ms", tr, th - C.T) @ co - yt)
    out.append((sigma, H, seed, r["err"], eg, eo, sh.get("family"), sh.get("mu"), sh.get("gamma")))
import statistics as st
for s in (0.01, 0.05, 0.1):
    rows = [o for o in out if o[0] == s]
    print(f"sigma={s}: last-piece {st.median(o[3] for o in rows):.4f} | global-on-selected {st.median(o[4] for o in rows):.4f} | oracle-global {st.median(o[5] for o in rows):.4f}")
mus = [o[7] for o in out if o[6] == "ET"]; gs = [o[8] for o in out if o[6] == "ET"]
print("selected ET mu median", st.median(mus), "gamma median", st.median(gs), "true mu 1.3 gamma", C.OM["S1"])

# --- (d) post-hoc: ms continuation with a FINE 2-D (mu, gamma) search by the same forward validation.
#     Declared after the main run; reported separately, not as the rule's ms result.
import a2core as C2
def ms_fit_forecast(sh, K, a, b, xs, ys, tq):
    f = C2.Fit("ms", sh, K, a, b, xs, ys); return f(tq)
dd = []
MUS = np.geomspace(0.6, 2.4, 13); GF = np.geomspace(0.94, 1.06, 9)
for r in R:
    if r["method"] != "ms_free" or r["sigma"] not in (0.05, 0.1):
        continue
    sigma, H, seed = r["sigma"], r["H"], r["seed"]
    rng = np.random.default_rng(10_000 + seed); ph = rng.uniform(0, 2 * np.pi, 2)
    y = C.signal("S1", x, ph) + sigma * np.random.default_rng(20_000 + seed).standard_normal(C.N)
    nh = int(round(H / dt)); th = C.T + dt * np.arange(1, nh + 1); yt = C.signal("S1", th, ph)
    nv = nh; Tv = x[C.N - 1 - nv]; xv = x[C.N - nv:]; yv = y[C.N - nv:]
    g0 = r["shape"]["gamma"]; K = r["K"]; best = (np.inf, None)
    for mu in MUS:
        for gm in GF:
            sh = {"family": "ET", "mu": float(mu), "gamma": float(g0 * gm)}
            if not (C.ms_ok(sh, K, 0.0, Tv, False) and C.ms_ok(sh, K, 0.0, C.T, False)):
                continue
            try:
                v = C.rmse(ms_fit_forecast(sh, K, 0.0, Tv, x[: C.N - nv], y[: C.N - nv], xv) - yv)
            except Exception:
                continue
            if v < best[0]: best = (v, sh)
    if best[1] is None: continue
    e = C.rmse(ms_fit_forecast(best[1], K, 0.0, C.T, x, y, th) - yt)
    dd.append((sigma, e, best[1]["mu"]))
for s in (0.05, 0.1):
    rows = [o for o in dd if o[0] == s]
    if rows: print(f"(d) 2-D fine search sigma={s}: median {st.median(o[1] for o in rows):.4f}, mu median {st.median(o[2] for o in rows):.2f}, n={len(rows)}")
