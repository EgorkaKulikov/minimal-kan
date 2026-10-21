# -*- coding: utf-8 -*-
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
T = json.load(open("raw/scoutC_time_8-16-32-64-128-256-512-1024.json"))
FW = json.load(open("raw/scoutC_fwd.json"))
A = json.load(open("raw/scoutC_analysis.json"))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
lab = {"ms_sparse": "min. spline (sparse)", "ms_dense": "min. spline (dense)", "bspl_effkan": "cubic B (efficient-kan)",
       "cheb": "Chebyshev", "fourier": "Fourier", "rbf": "RBF"}
for m in lab:
    Ks = sorted({r["K"] for r in T if r["method"] == m})
    v = [sorted(r["cpu_s"] for r in T if r["method"] == m and r["K"] == K)[0] * 1e3 for K in Ks]
    ax[0].loglog(Ks, v, "o-", label=lab[m], ms=3)
for m in ("ms_sparse", "cheb", "fourier", "rbf", "bspl_effkan"):
    Ks = sorted({r["K"] for r in FW if r["method"] == m})
    ax[0].loglog(Ks, [[r["cpu_fwd_s"] * 1e3 for r in FW if r["method"] == m and r["K"] == K][0] for K in Ks], "x--", lw=.7, ms=4, color="gray" if m != "ms_sparse" else "C0")
ax[0].set_xlabel("basis functions per edge K"); ax[0].set_ylabel("CPU ms, batch 4096 (o fwd+bwd, x fwd)")
ax[0].set_title("(a) cost of one layer [2,1]"); ax[0].legend(fontsize=6)
for eps, mk in (("0.001", "o"), ("1e-05", "s")):
    xs, ys, xb, yb = [], [], [], []
    for t in A["targets"]:
        if t["eps"] == eps and "ratio_global" in t:
            xs.append(t["P_ms"]); ys.append(t["ratio_global"])
            if "bspl3" in t["bases"]:
                xb.append(t["P_ms"]); yb.append(t["bases"]["bspl3"]["cost"] / t["cost_ms"])
    ax[1].semilogx(xs, ys, mk, alpha=.6, label=f"best global base, eps={eps}")
    ax[1].semilogx(xb, yb, mk, mfc="none", alpha=.6, label=f"cubic B (efficient-kan), eps={eps}")
ax[1].axhline(1, color="k", lw=.7); ax[1].set_yscale("log")
ax[1].set_xlabel("P_eps of min. spline"); ax[1].set_ylabel("cost(base)/cost(min. spline) at equal error")
ax[1].set_title("(b) cost at equal error, scouts 1-2"); ax[1].legend(fontsize=6)
try:
    E = json.load(open("raw/scoutE_analysis.json"))
    for m in ("ms", "bspl", "cheb", "fourier", "rbf"):
        Ps = sorted({int(k.split("|")[0]) for k in E if k.endswith("|L2|" + m)})
        v = [E[f"{P}|L2|{m}"]["best"].get("add2d_harm_exp", (float("nan"),))[0] for P in Ps]
        ax[2].loglog(Ps, v, "o-", label=m, ms=3)
    ax[2].set_xlabel("P per edge"); ax[2].set_ylabel("test RMSE (best lr, median 3 seeds)")
    ax[2].set_title("(c) [2,5,1], add2d_harm_exp, 500 Adam steps"); ax[2].legend(fontsize=7)
except FileNotFoundError:
    pass
plt.tight_layout()
plt.savefig(sys.argv[1] if len(sys.argv) > 1 else "scoutCE.pdf")
print("ok")
