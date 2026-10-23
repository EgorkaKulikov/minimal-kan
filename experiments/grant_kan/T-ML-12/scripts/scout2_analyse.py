"""Analysis of scout-2 T-ML-12 (not a protocol run). Writes a table and a figure."""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw", "scout2")
OUTD = sys.argv[1] if len(sys.argv) > 1 else RAW
BASES = ["ms_B", "bspl3", "cheb", "fourier_ext", "fourier_per", "rbf"]
EPS = (1e-3, 1e-5)


def curve(rows, m):
    r = [x for x in rows if x["method"] == m and x["status"] == "ok"]
    return [x["P"] for x in r], [x["test"] for x in r], r


def stable_part(P, E):
    """Cut the curve at the first blow-up (error > 10 x running minimum): LSQ instability of
    the basis on uniform random samples (polynomial LSQ needs N ~ K^2 points), not approximation."""
    out_P, out_E, run = [], [], np.inf
    for p, e in zip(P, E):
        if e > 10 * run:
            break
        run = min(run, e)
        out_P.append(p); out_E.append(e)
    return out_P, out_E


def p_eps(rows, m, eps):
    """First P from which E <= eps holds on the stable part of the curve (None: not reached)."""
    P, E, _ = curve(rows, m)
    P, E = stable_part(P, E)
    for i in range(len(P)):
        if all(e <= eps for e in E[i:]):
            return P[i]
    return None


def blowup(rows, m):
    P, E, _ = curve(rows, m)
    sp, _ = stable_part(P, E)
    return P[len(sp)] if len(sp) < len(P) else None


def fmt(p):
    return ">1537" if p is None else str(p)


def main():
    res = []
    for f in sorted(glob.glob(os.path.join(RAW, "*.json"))):
        d = json.load(open(f))
        rows = d["rows"]
        rec = dict(name=d["target"], cfg=d["cfg"], pe={})
        for m in ["ms"] + BASES:
            rec["pe"][m] = {e: p_eps(rows, m, e) for e in EPS}
        _, _, r = curve(rows, "ms")
        rec["ms_shape"] = r[-1]["shape"] if r else None
        res.append(rec)
    lines = ["| target | ω·L | m | μ | eps | ms | B2 | B3 | Cheb | F_ext | F_per | RBF | best base / ms |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rec in res:
        c = rec["cfg"]
        for e in EPS:
            pe = rec["pe"]
            ms = pe["ms"][e]
            bb = [pe[b][e] for b in BASES if pe[b][e] is not None]
            best = min(bb) if bb else None
            if ms is None and best is None:
                ratio = "both cens."
            elif ms is None:
                ratio = f"< {best/1537:.2f} (ms cens.)"
            elif best is None:
                ratio = f"> {1537/ms:.1f} (bases cens.)"
            else:
                ratio = f"{best/ms:.2f}"
            lines.append(f"| {rec['name']} | {2*c['omega']:.0f} | {c['m']} | {c['mu']} | {e:g} | "
                         + " | ".join(fmt(pe[m][e]) for m in ["ms"] + BASES) + f" | {ratio} |")
    open(os.path.join(OUTD, "scout2-table.md"), "w").write("\n".join(lines) + "\n")
    json.dump([{**r, "pe": {m: {str(k): v for k, v in d.items()} for m, d in r["pe"].items()}} for r in res],
              open(os.path.join(OUTD, "scout2-summary.json"), "w"), indent=1, default=str)
    bl = {rec["name"]: {m: None for m in ["ms"] + BASES} for rec in res}
    for f in sorted(glob.glob(os.path.join(RAW, "*.json"))):
        d = json.load(open(f))
        for m in ["ms"] + BASES:
            bl[d["target"]][m] = blowup(d["rows"], m)
    json.dump(bl, open(os.path.join(OUTD, "scout2-blowup.json"), "w"), indent=1)
    figure(OUTD)
    print("\n".join(lines))


def figure(outd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = ["osc_W20_m1", "osc_W100_m1", "osc_W100_m5", "dosc_W100_m3"]
    lab = {"ms": "minimal (selected)", "ms_B": "quadratic B", "bspl3": "cubic B", "cheb": "Chebyshev",
           "fourier_ext": "Fourier (ext.)", "fourier_per": "Fourier (per.)", "rbf": "RBF"}
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for a, nm in zip(ax, pick):
        fp = os.path.join(RAW, nm + ".json")
        if not os.path.exists(fp):
            a.set_title(nm + " (missing)"); continue
        d = json.load(open(fp))
        for m in ["ms"] + BASES:
            P, E, _ = curve(d["rows"], m)
            P, E = stable_part(P, E)
            a.loglog(P, E, "-o" if m == "ms" else "-", ms=3, lw=2.2 if m == "ms" else 1, label=lab[m])
        c = d["cfg"]
        a.set_title(f"$\\omega L$={2*c['omega']:.0f}, m={c['m']}, $\\mu$={c['mu']}")
        a.axhline(1e-3, color="k", lw=0.5, ls=":"); a.axhline(1e-5, color="k", lw=0.5, ls=":")
        a.set_xlabel("P"); a.grid(alpha=0.3)
    ax[0].set_ylabel("test RMSE"); ax[-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outd, "scout2-T-ML-12.pdf")); plt.close(fig)


if __name__ == "__main__":
    main()
