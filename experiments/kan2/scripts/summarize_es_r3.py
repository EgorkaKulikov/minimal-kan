"""r3 supplement to summarize_es.py (JSON read only): EP degeneracy vs p*h_max, solver fields,
two-factor decomposition of log10 E_layer for {B,TE,EP} and the {B,TE} control.

python summarize_es_r3.py >> raw/ES-summary.txt
"""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es_common as C  # noqa: E402

RAW = _P.RAW
GRIDS = ("uniform", "shishkin_right", "geometric")
R = []
for part in ("a", "b"):
    R += [(f"ES1-bl-{part}.json", r) for r in json.loads((RAW / f"ES1-bl-{part}.json").read_text())["records"]]
key = lambda r: f"{r['f']},{r['eps']:g},{r['N']},{r['grid']},{r['scheme']},{r['gen']}"
print("\n# r3 supplement (summarize_es_r3.py; raw/ES1-bl-a.json, raw/ES1-bl-b.json)")
print("status:", dict(Counter(r["status"] for _, r in R)))
print("cond=null (inf) by gen:", dict(Counter(r["gen"] for _, r in R if r["status"] == "ok" and r.get("cond") is None)))
print("n_degen>0 by gen:", dict(Counter(r["gen"] for _, r in R if (r.get("n_degen") or 0) > 0)))
print("E>1e10 cells (any gen):", sum(1 for _, r in R if r["status"] == "ok" and r["E"] > 1e10))

EP = [(fn, r) for fn, r in R if r["gen"] == "EP" and r["status"] == "ok"]
def ph(r):  # EP pair p = 1/eps (q = 2/eps), h_max of the grid
    x = C.grid(r["grid"], r["N"], r["eps"])
    return float((x[1:] - x[:-1]).max()) / r["eps"]
print(f"\nEP ok cells n={len(EP)}; n_degen>0: {sum(r['n_degen'] > 0 for _, r in EP)}; "
      f"E>=0.5: {sum(r['E'] >= .5 for _, r in EP)}; both: {sum(r['n_degen'] > 0 and r['E'] >= .5 for _, r in EP)}; "
      f"max coef_max={max(r['coef_max'] or math.inf for _, r in EP):.2e}; max E={max(r['E'] for _, r in EP):.2e}")
print("EP by (eps, grid): n | n_degen>0 | E>=0.5 | p*h_max range | median E, median E0 (degen cells)")
for e in (0.1, 0.01, 0.001, 0.0001):
    for g in GRIDS:
        s = [r for _, r in EP if r["eps"] == e and r["grid"] == g]
        d = [r for r in s if r["n_degen"] > 0]
        P = [ph(r) for r in s]
        md = (f"{np.median([r['E'] for r in d]):.2e}, {np.median([r['E0'] for r in d]):.2e}") if d else "-"
        print(f"  eps={e:g} {g}: {len(s)} | {len(d)} | {sum(r['E'] >= .5 for r in s)} | "
              f"{min(P):.3g}..{max(P):.3g} | {md}")
pd = [ph(r) for _, r in EP if r["n_degen"] > 0]
pn = [ph(r) for _, r in EP if r["n_degen"] == 0]
print(f"EP p*h_max: degen min={min(pd):.3g} max={max(pd):.3g}; non-degen min={min(pn):.3g} max={max(pn):.3g}")
for lo, hi in ((0, 10), (10, 30), (30, 100), (100, 1e9)):
    s = [r for _, r in EP if lo <= ph(r) < hi]
    print(f"  p*h_max in [{lo:g},{hi:g}): n={len(s)} degen={sum(r['n_degen'] > 0 for r in s)} "
          f"E>=0.5={sum(r['E'] >= .5 for r in s)} max E0={max([r['E0'] for r in s] or [math.nan]):.2e}")
w = max(EP, key=lambda p: p[1]["E"])
print(f"EP worst E: {w[0]}:{key(w[1])} E={w[1]['E']:.2e} E0={w[1]['E0']:.2e} n_degen={w[1]['n_degen']} "
      f"cond_rownorm={w[1]['cond_rownorm']} coef_max={w[1]['coef_max']:.2e}")

idx = {(r["f"], r["scheme"], r["grid"], r["eps"], r["N"], r["gen"]): r for _, r in R if r["status"] == "ok"}
eN = sorted({(r["eps"], r["N"]) for _, r in R}, key=lambda p: (-p[0], p[1]))
for gens in (("B", "TE", "EP"), ("B", "TE")):
    print(f"\n# two-factor log10 E_layer, f2, gens={gens} x {GRIDS}")
    lead, exc, qg, qr = Counter(), [], [], []
    for s in ("quarter", "node04"):
        for e, N in eN:
            Y = np.array([[math.log10(max(idx.get(("f2", s, g, e, N, k), {}).get("E_layer", np.nan), 1e-16))
                           for g in GRIDS] for k in gens])
            if not np.isfinite(Y).all():
                exc.append((s, e, N)); continue
            mu, rg, cg = Y.mean(), Y.mean(1), Y.mean(0)
            sg, sr = len(GRIDS) * ((rg - mu) ** 2).sum(), len(gens) * ((cg - mu) ** 2).sum()
            se = ((Y - rg[:, None] - cg[None, :] + mu) ** 2).sum()
            L = "gen" if sg > sr else "grid"
            lead[L] += 1
            if L == "grid" or e <= 1e-3:
                print(f"  {s} eps={e:g} N={N}: SS_gen={sg:.3g} SS_grid={sr:.3g} SS_res={se:.3g} -> {L}")
            if s == "quarter":
                qg.append(sg); qr.append(sr)
            lead[(L, e <= 1e-3)] += 1
            lead[("res>grid", e <= 1e-3)] += se > sr
    print(f"  triples={sum(lead[k] for k in ('gen', 'grid'))} lead={dict(lead)} excluded={exc}")
    print(f"  quarter SS_gen {min(qg):.3g}..{max(qg):.3g}; SS_grid {min(qr):.3g}..{max(qr):.3g}")

print("\n# EP detail")
nd = [(fn, r) for fn, r in EP if r["n_degen"] == 0 and r["E"] >= .5]
print("EP n_degen=0 and E>=0.5 by (scheme, f):", dict(Counter((r["scheme"], r["f"]) for _, r in nd)))
print("EP all by scheme: E>=0.5", dict(Counter(r["scheme"] for _, r in EP if r["E"] >= .5)),
      "n_degen>0", dict(Counter(r["scheme"] for _, r in EP if r["n_degen"] > 0)))
big = [(fn, r) for fn, r in EP if r["E"] > 1e10]
print("EP E>1e10:", len(big), "by (eps,grid):", dict(Counter((r["eps"], r["grid"]) for _, r in big)),
      "by scheme:", dict(Counter(r["scheme"] for _, r in big)),
      "cond=null among them:", sum(r["cond"] is None for _, r in big))
print("EP n_degen>0 & E<1e10: E range %.2e..%.2e" % (
    min(r["E"] for _, r in EP if r["n_degen"] > 0 and r["E"] <= 1e10),
    max(r["E"] for _, r in EP if r["n_degen"] > 0 and r["E"] <= 1e10)))
print("EP n_degen=0: max E0=%.2e, max E=%.2e" % (max(r["E0"] for _, r in EP if r["n_degen"] == 0),
                                                 max(r["E"] for _, r in EP if r["n_degen"] == 0)))
q = [r for _, r in EP if r["scheme"] == "quarter" and r["n_degen"] == 0]
print("EP quarter non-degen: n=%d max E=%.2e" % (len(q), max(r["E"] for r in q)))
print("\n# two-factor {B,TE,EP} restricted to triples with n_degen=0 in all 3 EP cells")
lead, exc = Counter(), []
for s in ("quarter", "node04"):
    for e, N in eN:
        cs = [idx.get(("f2", s, g, e, N, "EP"), {}) for g in GRIDS]
        if any(c.get("n_degen", 1) > 0 for c in cs):
            exc.append((s, e, N)); continue
        Y = np.array([[math.log10(max(idx[("f2", s, g, e, N, k)]["E_layer"], 1e-16)) for g in GRIDS]
                      for k in ("B", "TE", "EP")])
        mu, rg, cg = Y.mean(), Y.mean(1), Y.mean(0)
        sg, sr = 3 * ((rg - mu) ** 2).sum(), 3 * ((cg - mu) ** 2).sum()
        se = ((Y - rg[:, None] - cg[None, :] + mu) ** 2).sum()
        lead["gen" if sg > sr else "grid"] += 1
        print(f"  {s} eps={e:g} N={N}: SS_gen={sg:.3g} SS_grid={sr:.3g} SS_res={se:.3g}")
print(f"  kept={sum(lead.values())} lead={dict(lead)} excluded({len(exc)})={exc}")

print("\n# r3 vs before-r3 (raw/*.before-r3.json): max relative change of E by gen, ok in both")
kk = lambda r: (r["f"], r["eps"], r["N"], r["grid"], r["scheme"], r["gen"])
for part in ("a", "b"):
    if not (RAW / f"ES1-bl-{part}.before-r3.json").exists():   # pre-fix working copies are not in the repository
        print(f"  ES1-bl-{part}: before-r3 file not available, comparison skipped")
        continue
    old = {kk(r): r for r in json.loads((RAW / f"ES1-bl-{part}.before-r3.json").read_text())["records"]}
    new = {kk(r): r for _, r in R if _ == f"ES1-bl-{part}.json"}
    for g in ("B", "TE", "CB3", "CHEB", "EP"):
        d = [abs(new[x]["E"] - old[x]["E"]) / old[x]["E"] for x in new if x[5] == g and old[x]["status"] == "ok"
             and math.isfinite(old[x]["E"]) and old[x]["E"] > 0]
        print(f"  ES1-bl-{part} {g}: n={len(d)} max rel dE={max(d):.2e}")
    print(f"  ES1-bl-{part} before-r3: EP ok E>1e10={sum(r['gen'] == 'EP' and r['status'] == 'ok' and r['E'] > 1e10 for r in old.values())} "
          f"errors={sum(r['status'] != 'ok' for r in old.values())}")
