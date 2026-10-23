"""Scout D2 aggregation: raw/*.json -> tables (markdown) + figure."""
import json, os, glob, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
OUTFIG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "scoutD2.png")


def load(block):
    runs = {}
    for f in sorted(glob.glob(os.path.join(RAW, f"{block}_s*.json"))):
        s = int(f.rsplit("_s", 1)[1].split(".")[0])
        runs[s] = json.load(open(f))
    return runs


def table(block, targets):
    runs = load(block)
    if not runs:
        return f"(no {block} data)\n", None
    keys = sorted(next(iter(runs.values())).keys())
    meths = []
    for k in keys:
        _, m, r = k.split("|")
        if (m, r) not in meths:
            meths.append((m, r))
    lines = [f"### {block}  (seeds {sorted(runs)})", "",
             "| method | remedy | " + " | ".join(f"{t} ACC | {t} BWT | {t} Fmed" for t in targets) + " |",
             "|---|---|" + "---|---|---|" * len(targets)]
    agg = {}
    for m, r in meths:
        row = [m, r]
        for t in targets:
            k = f"{t}|{m}|{r}"
            v = [runs[s][k] for s in runs if k in runs[s]]
            if not v:
                row += ["—"] * 3; continue
            acc = float(np.median([x["ACC"] for x in v])); bwt = float(np.median([x["BWT"] for x in v]))
            fm = float(np.median([x["Fmed"] for x in v]))
            agg[(t, m, r)] = (acc, bwt, fm, [x["ACC"] for x in v])
            row += [f"{acc:.2e}", f"{bwt:+.1e}", f"{fm:.1f}"]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n", agg


def best_other(agg, t, exclude=("ms", "ms_resel")):
    c = [(v[0], m, r) for (tt, m, r), v in agg.items() if tt == t and m not in exclude]
    return min(c) if c else None


def summary(agg, targets, label):
    out = [f"**{label}: ms (no remedy) vs best competitor incl. replay/EWC**", ""]
    for t in targets:
        cand = [(agg[(t, m, "naive")][0], m) for m in ("ms", "ms_resel") if (t, m, "naive") in agg]
        if not cand:
            continue
        ms_acc, msm = min(cand)
        b = best_other(agg, t)
        bl = best_other(agg, t, exclude=("ms", "ms_resel", "B2", "B3", "rbf"))
        loc = [(agg[(t, m, "naive")][0], m) for m in ("B2", "B3") if (t, m, "naive") in agg]
        s = f"- {t}: {msm} naive ACC {ms_acc:.2e}; best other {b[1]}/{b[2]} {b[0]:.2e} (ratio other/ms = {b[0]/ms_acc:.2f})"
        if bl:
            s += f"; best global {bl[1]}/{bl[2]} {bl[0]:.2e} (ratio {bl[0]/ms_acc:.2f})"
        if loc:
            lb = min(loc); s += f"; best local-B naive {lb[1]} {lb[0]:.2e} (ratio {lb[0]/ms_acc:.2f})"
        out.append(s)
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    txt = []
    t1, a1 = table("1d", ["c1", "c2", "c3"]); txt.append(t1)
    if a1: txt.append(summary(a1, ["c1", "c2", "c3"], "1-D edge"))
    t2, a2 = table("2d21", ["a1", "a2"]); txt.append(t2)
    if a2: txt.append(summary(a2, ["a1", "a2"], "KAN [2,1]"))
    t3, a3 = table("2d5", ["a1", "a2"]); txt.append(t3)
    if a3: txt.append(summary(a3, ["a1", "a2"], "KAN [2,5,1]"))
    print("\n".join(txt))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        panels = [(a1, "c1", "1-D sin"), (a1, "c2", "1-D damped sin"), (a2, "a1", "[2,1] a1"), (a3, "a1", "[2,5,1] a1")]
        panels = [p for p in panels if p[0]]
        fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6))
        axs = np.atleast_1d(axs)
        for ax, (agg, t, title) in zip(axs, panels):
            items = sorted([(v[0], f"{m}/{r}") for (tt, m, r), v in agg.items() if tt == t])
            ax.barh([i[1] for i in items], [i[0] for i in items],
                    color=["C3" if i[1].startswith("ms") else ("C0" if i[1].split("/")[0] in ("B2", "B3", "rbf") else "C7")
                           for i in items])
            ax.set_xscale("log"); ax.set_title(title, fontsize=9); ax.tick_params(labelsize=7)
            ax.set_xlabel("ACC = mean test RMSE after all tasks", fontsize=7)
        fig.tight_layout(); fig.savefig(OUTFIG, dpi=130)
        print("figure", OUTFIG)
    except Exception as e:
        print("figure failed", e)
