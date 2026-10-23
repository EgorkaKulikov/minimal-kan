"""Figure for T-ML-6 (fig:cost-deriv (b) in the protocol): generated from raw/analysis.json only."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(here, "raw", "analysis.json")))
NS = [5, 10, 20, 40]
M = d["medians_all"]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
tg = "f_T+0.05"
for v, lab, st in [("B", "B (quadratic)", "o-"), ("T", r"T, $\gamma=3$", "s-"),
                   ("cubicB", "cubic B (control)", "^--"), ("cheb", "Chebyshev (control)", "d:")]:
    ax[0].loglog(NS, [M[f"{tg}|{v}|{n}"] for n in NS], st, label=lab)
ax[0].set_xlabel("number of intervals $n$")
ax[0].set_xticks(NS); ax[0].set_xticklabels([str(n) for n in NS]); ax[0].minorticks_off()
ax[0].set_ylabel(r"$e'$ (median over 5 seeds)")
ax[0].set_title(r"target $\sin(3(1+\delta)t+0.4)$, $\delta=+5\,\%$", fontsize=9)
ax[0].legend(fontsize=7)
deltas = [-35, -20, -5, 5, 20, 35]
for n, st in zip(NS, ["o-", "s-", "^-", "d-"]):
    rs = []
    for dd in deltas:
        key = f"f_T{'+' if dd > 0 else '-'}{abs(dd) / 100:.2f}"
        rs.append(next(c["r"] for c in d["H6b_cells"] if c["n"] == n and c["target"] == key))
    ax[1].semilogy(deltas, rs, st, label=f"$n={n}$")
ax[1].axhline(1.0, color="k", lw=0.8)
ax[1].set_xlabel(r"detuning $\delta$, %")
ax[1].set_ylabel(r"$r=e'_B/e'_T$")
ax[1].legend(fontsize=7)
fig.tight_layout()
os.makedirs(os.path.join(here, "figures"), exist_ok=True)
fig.savefig(os.path.join(here, "figures", "fig_tml6.pdf"))
fig.savefig(os.path.join(here, "figures", "fig_tml6.png"), dpi=130)
print("ok")
