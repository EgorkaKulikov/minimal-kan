"""Post-hoc diagnostic (declared after the main run; not the rule's result): forecast with ONE global
piece of V_ET (3-param LSQ on the whole window) and (mu, gamma) chosen by the same forward validation
on a fine 2-D grid around the FFT peak. Compared with AR on S1, S2 (in-space) and S6 (control)."""
import os, sys, json, statistics as st
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import a2core as C
x = np.linspace(0.0, C.T, C.N); dt = C.T / (C.N - 1)
MUS = np.concatenate([[0.0], np.geomspace(0.1, 4.0, 30)])
def fit(mu, g, xs, ys):
    Q = C.piece("ms", {"family": "ET", "mu": mu, "gamma": g}, xs - xs[-1]); return np.linalg.lstsq(Q, ys, rcond=None)[0]
def fc(mu, g, c, t0, tq):
    return C.piece("ms", {"family": "ET", "mu": mu, "gamma": g}, tq - t0) @ c
for name in ("S1", "S2", "S6"):
    R = json.load(open(os.path.join(HERE, "raw", f"A2_{name}.json")))["records"]
    for sigma in (0.01, 0.05, 0.1):
        eg, ea = [], []
        for H in (0.1, 0.25, 0.5):
            nh = int(round(H / dt)); th = C.T + dt * np.arange(1, nh + 1); nv = nh
            for seed in (1, 2, 3, 4, 5):
                rng = np.random.default_rng(10_000 + seed); ph = rng.uniform(0, 2 * np.pi, 2)
                y = C.signal(name, x, ph) + sigma * np.random.default_rng(20_000 + seed).standard_normal(C.N)
                yt = C.signal(name, th, ph)
                xa, ya, xv, yv = x[: C.N - nv], y[: C.N - nv], x[C.N - nv:], y[C.N - nv:]
                f = np.fft.rfftfreq(len(xa), dt); P = np.abs(np.fft.rfft(ya - ya.mean())); g0 = 2 * np.pi * f[1 + np.argmax(P[1:])]
                best = (np.inf, None)
                for g in g0 * np.geomspace(0.85, 1.15, 61):
                    for mu in MUS:
                        c = fit(mu, g, xa, ya); v = C.rmse(fc(mu, g, c, xa[-1], xv) - yv)
                        if v < best[0]: best = (v, (mu, g))
                mu, g = best[1]; c = fit(mu, g, x, y); eg.append(C.rmse(fc(mu, g, c, x[-1], th) - yt))
                ea += [r["err"] for r in R if r["method"] == "ar" and r["sigma"] == sigma and r["H"] == H and r["seed"] == seed]
        print(f"{name} sigma={sigma}: global-ET(2D fine) {st.median(eg):.4f}  AR {st.median(ea):.4f}  ratio AR/ms {st.median(ea)/st.median(eg):.2f}")
