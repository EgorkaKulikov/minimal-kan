"""r4 (A-17): ES1/ES3 summaries without failed cells; JSON read only.
Failed cell (A-17): E>=0.5 or E_layer>=0.5; its E is not interpreted.
python summarize_es_r4.py > raw/ES-summary-r4.txt
"""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es_common as C  # noqa: E402

RAW = _P.RAW
GRIDS, SCH = ("uniform", "shishkin_right", "geometric"), ("quarter", "node04", "mid")
MACH, FAIL = 1e-13, 0.5
R = []
for p in ("a", "b"):
    R += [r for r in json.loads((RAW / f"ES1-bl-{p}.json").read_text())["records"] if r["status"] == "ok"]
R3 = [r for r in json.loads((RAW / "ES3-odes.json").read_text())["records"] if r["status"] == "ok"]
bad = lambda r: any(x is not None and (not math.isfinite(x) or x >= FAIL) for x in (r["E"], r.get("E_layer")))
key = lambda r: f"{r['f']},{r['eps']:g},{r['N']},{r['grid']},{r['scheme']},{r['gen']}"
k3 = lambda r: f"{r['problem']},{r['eps']},{r['N']},{r['grid']},{r['gen']}"
idx = {(r["f"], r["scheme"], r["grid"], r["eps"], r["N"], r["gen"]): r for r in R}
print("# r4 A-17 (summarize_es_r4.py; raw/ES1-bl-a.json, raw/ES1-bl-b.json, raw/ES3-odes.json)")
print("ES1 ok by gen:", dict(Counter(r["gen"] for r in R)), "| failed by gen:", dict(Counter(r["gen"] for r in R if bad(r))))

print("\n# H-ES1 with A-17 (f2, E_layer B vs TE, eps*N<=1; WIN r>=2, LOSS r<=0.5)")
out, rat, nel = Counter(), {"quarter": [], "node04": []}, 0
for (f, s, g, e, N, k), te in sorted(idx.items()):
    if f != "f2" or k != "TE" or s not in rat or e * N > 1:
        continue
    b = idx[(f, s, g, e, N, "B")]
    fb, ft, r = bad(b), bad(te), b["E_layer"] / te["E_layer"]
    nel += b["E_layer"] >= FAIL and b["E"] < FAIL
    if fb or ft:
        o = "WIN (B fail)" if fb and not ft else ("LOSS (TE fail)" if ft and not fb else "both fail")
    else:
        o = "WIN" if r >= 2 else ("LOSS" if r <= .5 else "PARITY")
        rat[s].append((round(r, 3), g, e, N))
    out[(s, o)] += 1
print("by (scheme, outcome):", dict(out))
print("total:", dict(Counter(o for (_, o) in out.elements())), "n =", sum(out.values()),
      f"| B failed by E_layer only (E<0.5): {nel}")
for s, v in rat.items():
    print(f"{s} B/TE, both non-failed: n={len(v)} min {min(v)} max {max(v)}")

print("\n# fail share k/n by (eps, grid, scheme), f1+f2 x N=8..64 [f2 only]")
for e in (0.1, 0.01, 0.001, 0.0001):
    for g in GRIDS:
        row = []
        for s in SCH:
            for k in ("B", "TE"):
                c = [r for r in R if (r["eps"], r["grid"], r["scheme"], r["gen"]) == (e, g, s, k)]
                c2 = [r for r in c if r["f"] == "f2"]
                if c:
                    row.append(f"{s}/{k} {sum(map(bad, c))}/{len(c)} [{sum(map(bad, c2))}/{len(c2)}]")
        print(f"  eps={e:g} {g}: " + "; ".join(row))
for g in GRIDS:
    s = []
    for k in ("B", "TE"):
        for sc in (("quarter", "node04"), SCH):
            c = [r for r in R if r["eps"] <= 1e-3 and r["grid"] == g and r["gen"] == k and r["scheme"] in sc]
            if c and not (k == "TE" and sc == SCH):
                s.append(f"{k} {'q+n04' if len(sc) == 2 else 'all'} {sum(map(bad, c))}/{len(c)}")
    print(f"eps<=1e-3 {g}: " + "; ".join(s))

eN = sorted({(r["eps"], r["N"]) for r in R}, key=lambda p: (-p[0], p[1]))
for gens in (("B", "TE"), ("B", "TE", "EP")):
    print(f"\n# two-factor log10 E_layer, f2, gens={gens}, only triples without failed cells")
    lead, nf = Counter(), 0
    for s in ("quarter", "node04"):
        for e, N in eN:
            cs = [[idx[("f2", s, g, e, N, k)] for g in GRIDS] for k in gens]
            if any(bad(c) for row in cs for c in row):
                nf += 1
                continue
            Y = np.log10(np.maximum([[c["E_layer"] for c in row] for row in cs], 1e-16))
            mu, rg, cg = Y.mean(), Y.mean(1), Y.mean(0)
            sg, sr = len(GRIDS) * ((rg - mu) ** 2).sum(), len(gens) * ((cg - mu) ** 2).sum()
            se = ((Y - rg[:, None] - cg[None, :] + mu) ** 2).sum()
            L = "gen" if sg > sr else "grid"
            lead[L] += 1
            print(f"  {s} eps={e:g} N={N}: SS_gen={sg:.3g} SS_grid={sr:.3g} SS_res={se:.3g} -> {L}")
    print(f"  kept={sum(lead.values())} with failed cell={nf} lead={dict(lead)}")

print("\n# E/E0>10, non-failed ok cells with min(E,E0)>=1e-13 (EL: min(E_layer,E0_layer)>=1e-13)")
for k in ("B", "TE", "CB3", "CHEB"):
    a = [r for r in R if r["gen"] == k]
    da = [r for r in a if min(r["E"], r["E0"]) >= MACH]
    c = [r for r in da if not bad(r)]
    cl = [r for r in a if not bad(r) and min(r["E_layer"], r["E0_layer"]) >= MACH]
    m = max(c, key=lambda r: r["E"] / r["E0"])
    print(f"{k}: ok={len(a)} denom_all={len(da)} failed={sum(map(bad, a))} denom={len(c)} "
          f"E/E0>10={sum(r['E'] / r['E0'] > 10 for r in c)} | EL denom={len(cl)} "
          f"EL/E0L>10={sum(r['E_layer'] / r['E0_layer'] > 10 for r in cl)} | max E/E0={m['E'] / m['E0']:.4g} at {key(m)}")
    for s in (SCH if k == "B" else ()):
        cs = [r for r in c if r["scheme"] == s]
        m = max(cs, key=lambda r: r["E"] / r["E0"])
        print(f"  B {s}: {sum(r['E'] / r['E0'] > 10 for r in cs)}/{len(cs)} max {m['E'] / m['E0']:.4g} at {key(m)}")
print("ES3 failed cells:", [k3(r) for r in R3 if bad(r)])
for k in sorted({r["gen"] for r in R3}):
    c = [r for r in R3 if r["gen"] == k and not bad(r) and min(r["E"], r["E0"]) >= MACH]
    h = [r for r in c if r["E"] / r["E0"] > 10]
    m = max(h, key=lambda r: r["E"] / r["E0"], default=None)
    print(f"ES3 {k}: denom={len(c)} E/E0>10={len(h)}" + (f" max {m['E'] / m['E0']:.4g} at {k3(m)}" if m else ""))

print("\n# EP failures (values of E not printed)")
EP = [r for r in R if r["gen"] == "EP"]
ph = lambda r: float(np.diff(C.grid(r["grid"], r["N"], r["eps"])).max()) / r["eps"]
dg = lambda r: (r.get("n_degen") or 0) > 0
print(f"EP ok={len(EP)} failed={sum(map(bad, EP))} n_degen>0={sum(map(dg, EP))} "
      f"degen&failed={sum(dg(r) and bad(r) for r in EP)} nondegen&failed={sum(bad(r) and not dg(r) for r in EP)}")
for lo, hi in ((0, 10), (10, 30), (30, 100), (100, 1e9)):
    s = [r for r in EP if lo <= ph(r) < hi]
    print(f"  p*h_max [{lo:g},{hi:g}): n={len(s)} degen={sum(map(dg, s))} failed={sum(map(bad, s))}")
nd = [r for r in EP if bad(r) and not dg(r)]
print("EP nondegen&failed by (scheme,f):", dict(Counter((r["scheme"], r["f"]) for r in nd)),
      f"p*h_max range {min(map(ph, nd)):.3g}..{max(map(ph, nd)):.3g}")
print("EP non-failed p*h_max max:", f"{max(ph(r) for r in EP if not bad(r)):.3g}")
print("EP failed by eps:", {e: f"{sum(bad(r) for r in EP if r['eps'] == e)}/{sum(r['eps'] == e for r in EP)}"
                            for e in (0.1, 0.01, 0.001, 0.0001)})
