import json, os, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import abcore as C
OUT = os.path.join(os.environ.get("SCOUT_FIG_DIR", os.path.join(HERE, "raw")), "scoutAB.pdf")
A, B, SPLIT = -1.0, 0.6, 0.3
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
# (a) extrapolation of A3 with sigma=0.01, seed 1, P=25: ms (selected), fourier_fine, cheb, bspl3
name, P, sigma = "A3", 25, 0.01
rng = np.random.default_rng(1001); x = np.sort(rng.uniform(A, B, 2000))
y = C.tgt(name, x) + sigma * np.random.default_rng(78).standard_normal(x.size)
t = np.linspace(-1, 1.4, 1200)
ax[0].plot(t, C.tgt(name, t), "k", lw=2.2, label="target")
for meth, lab in (("ms", "minimal splines (space by validation)"), ("fourier_per", "Fourier, periodic"), ("cheb", "Chebyshev"), ("bspl3", "cubic B-spline")):
    r = C.fit_select_fwd(meth, P if meth != "fourier_per" else P, A, B, x, y, SPLIT, None)
    if r: ax[0].plot(t, r[0](t), lw=1.2, label=lab)
ax[0].axvspan(B, 1.4, color="0.9"); ax[0].set_ylim(-3, 3); ax[0].set_title("(a) A3 = damped oscillation, σ=0.01, P=25"); ax[0].legend(fontsize=7)
# (b) far-extrapolation RMSE, selected P, per target (sigma = 0 and 0.01)
T = json.load(open(os.path.join(HERE, "raw", "A_final.json")))
keys = [k for k in T]; meths = ["ms", "ms_fine", "bspl3", "cheb", "fourier_fine", "rbf"]
xs = np.arange(len(keys))
for i, m in enumerate(meths):
    v = [T[k]["row"].get(m, {}).get("e_far", np.nan) for k in keys]
    ax[1].scatter(xs + (i - 2.5) * 0.11, v, s=14, label=m)
ax[1].set_yscale("log"); ax[1].set_xticks(xs); ax[1].set_xticklabels([k.replace("|0.0", "").replace("|0.01", "*") for k in keys], fontsize=7)
ax[1].set_title("(b) RMSE on (1, 1.4]  (* = σ 0.01)"); ax[1].legend(fontsize=7, ncol=2)
# (c) scout B: test RMSE vs N for A3 sigma=0.01
S = json.load(open(os.path.join(HERE, "raw", "B_summary.json")))
for m in ("ms", "bspl3", "cheb", "fourier_ext", "rbf"):
    ax[2].loglog([50, 100, 200, 400, 800], [S["A3"][f"0.01_{N}"]["med"][m] for N in (50, 100, 200, 400, 800)], "o-", ms=3, label=m)
ax[2].set_xlabel("N train"); ax[2].set_title("(c) scout B: A3, σ=0.01, test RMSE"); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT); print("saved", OUT)
