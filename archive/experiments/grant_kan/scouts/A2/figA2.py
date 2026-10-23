import json, os, numpy as np
import matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(HERE, "raw", "A2_summary.json")))
OUT = os.path.join(os.environ.get("SCOUT_FIG_DIR", os.path.join(HERE, "raw")), "scoutA2.pdf")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ser = ["S1", "S2", "S3", "S4", "S5", "S6"]
for j, s in enumerate(ser):
    rr = [r for r in rows if r["series"] == s]
    ax[0].scatter([j + 0.1 * k - 0.4 for k in range(len(rr))], [r["ratio"] for r in rr], s=14)
ax[0].axhline(1, color="k", lw=0.8); ax[0].set_yscale("log"); ax[0].set_xticks(range(6)); ax[0].set_xticklabels(ser)
ax[0].set_ylabel("best baseline / ms_free  (>1: ms better)"); ax[0].set_title("Rule result: ms_free vs best baseline (all cells)")
d = {"S1": [(0.01, 0.58), (0.05, 1.49), (0.1, 1.46)], "S2": [(0.01, 0.23), (0.05, 0.83), (0.1, 1.36)], "S6": [(0.01, 0.13), (0.05, 0.69), (0.1, 1.00)]}
for s, v in d.items():
    ax[1].plot([a for a, b in v], [b for a, b in v], "o-", label=s)
ax[1].axhline(1, color="k", lw=0.8); ax[1].set_xscale("log"); ax[1].set_xlabel("noise sigma")
ax[1].set_ylabel("AR / global-ET (median over H, seeds)"); ax[1].set_title("Post-hoc: one global V_ET piece vs AR"); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT)
print("saved")
