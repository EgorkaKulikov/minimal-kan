"""ES2/ES4 summary; reads raw JSON only."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json
from collections import Counter as Cn, defaultdict
from pathlib import Path
import numpy as np
RAW = _P.RAW
F = lambda x: "-" if x is None else f"{x:.2e}"
md = lambda v: float(np.median(v)) if len(v) else None
et = lambda r: max(r["e_th"])
ld = lambda p: json.loads(p.read_text())["records"]
mE = lambda R, f: md([f(r) for r in R if f(r) < .5])
N = lambda R, f: sum(map(f, R))
rc = lambda R, m: N(R, lambda r: r[m]["recovered"])
a4 = lambda f, e: "n/a" if None in (f, e) or min(f, e) < 1e-13 else (
  "WIN" if f / e >= 2 else "LOSS" if f / e <= .5 else "PARITY")
SV = ("stlsq_grid", "stlsq_oracle")   # A-23; pre-A-23 JSON (stlsq.coarse|refined) = grid only
st = lambda r: r["stlsq"] if "stlsq_grid" in r["stlsq"] else {"stlsq_grid": r["stlsq"]}

def es2():
  G, out = defaultdict(list), Cn()
  for p in sorted(RAW.glob("ES2-*.json")):
    for r in ld(p):
      G[(r["fam"], tuple(r["th_true"]), r["n"], r["K"], r["sigma"])].append(r)
  print("== ES2: rec, medians (E_test<0.5), f=A-17, STLSQ g|o c/r cls T")
  for k, R in sorted(G.items()):
    o = R[0].get("in_proven_region") is False
    out[k[:3]] += o * len(R)
    s = f"{k[0]}{k[1]} n={k[2]} K={k[3]} s={k[4]}{' [OUT]' * o}"
    for m in ("s2b", "dir"):
      ok = [r for r in R if r[m]["E_test"] < .5]
      s += f" |{m} rec={rc(R, m)} eth={F(md([et(r) for r in ok]))}" + "".join(
        f" {q}={F(md([r[m][q] for r in ok]))}" for q in ("e_al", "E_test", "E_d1")) + f" f={len(R) - len(ok)}"
    Y = [st(r) for r in R if "stlsq" in r]
    for g, v in [(g, v) for g in SV for v in ("coarse", "refined") if Y and g in Y[0]]:
      X = [y[g] for y in Y]
      s += (f" |{g[6]}{v[0]} cls={N(X, lambda x: x[v]['cls_ok'])} T={md([x[v]['n_terms'] for x in X])}"
         f" Et={F(mE(X, lambda x: x[v]['E_test']))} f={N(X, lambda x: x[v]['E_test'] >= .5)}")
    print(s)
  print("== ES2 OUT records:", {f"{a}{b} n={c}": v for (a, b, c), v in out.items() if v})
  sel = sorted(k for k in G if k[2] == 4 and k[3] >= 200 and k[4] <= .02)
  tg, bad = sorted({k[:2] for k in sel}), Cn()
  print("== H-ES2 n=4 K>=200 s<=0.02: rec per (K,s)")
  for t in tg:
    ks = [k for k in sel if k[:2] == t]
    rw = {m: [rc(G[k], m) for k in ks] for m in ("s2b", "dir")}
    bad.update(m for m in rw if min(rw[m]) < 4)
    print(f"  {t[0]}{t[1]} {[k[3:] for k in ks]} {rw}")
  for m in ("s2b", "dir"):
    print(f"  {m}: targets <4/5: {bad[m]}/{len(tg)} -> {'REF' if bad[m] >= 2 else 'ok'}")
  Md = lambda k, m: mE(G[k], lambda r: r[m]["E_test"])
  print("  s2b vs dir (E_test):", dict(Cn(a4(Md(k, "dir"), Md(k, "s2b")) for k in sel)))
  for g, v in [(g, v) for g in SV for v in ("coarse", "refined")]:
    if not all("stlsq" in r and g in st(r) for k in sel for r in G[k]):
      continue
    c = Cn(a4(Md(k, "dir"), mE(G[k], lambda r: st(r)[g][v]["E_test"])) for k in sel)
    cl = sum(N(G[k], lambda r: st(r)[g][v]["cls_ok"]) < rc(G[k], "dir") for k in sel)
    nc, nr = sum(N(G[k], lambda r: st(r)[g][v]["cls_ok"]) for k in sel), sum(len(G[k]) for k in sel)
    print(f"  {g}-{v} vs dir: {dict(c)}; cls_ok {nc}/{nr}; cls<rec(dir) in {cl}/{len(sel)}" + (
       f" -> {'REF' if c['WIN'] + c['PARITY'] or cl < len(sel) else 'ok'}" if g == SV[0]
       else " (oracle: upper bound, no verdict)"))
  print("== ES2 vs n (K>=200,s<=0.02): rec s2b/dir, eth")
  for t in tg:
    print(f"  {t[0]}{t[1]}", *(f"| n={n}: {rc(R, 's2b')}/{rc(R, 'dir')} of {len(R)} eth={F(md([et(r) for r in R]))}"
       for n in (4, 8, 16) for R in [[r for k in G if k[:3] == (*t, n) and k[3] >= 200 and k[4] <= .02 for r in G[k]]]))

def es4():
  print("== ES4: A-4 vs m1 E(delta=0)")
  H = dict(i=[], ii=[], iii=[], iv=[])
  for p in ("f1", "f2", "ET"):
    for o in ld(RAW / f"ES4-{p}.json"):
      c, M2, M3 = f"{p} eps={o['eps']} {o['grid']}", o["mode2"], o["mode3"]
      z = [r for r in o["mode1"] if r["delta"] == 0][0]["E"]
      print(f"-- {c} th*={o['th_true']} m1", *(f"{r['axis']}:{r['delta']}:{F(r['E'])}" for r in o["mode1"]))
      print("   slopes", {k: round(v, 3) for k, v in o["slopes"].items()})
      H["i"] += [v for k, v in o["slopes"].items() if k.endswith("_E0") and p != "f2"]
      g = o.get("neg_control")
      if g:
        print(f"   neg: th={g['th']} eth={F(et(g))} E={F(g['E'])} J={F(g['J'])} J*={F(g['J_true'])}")
        H["iv"] += [et(g)] * (p == "f2")
      for s in sorted({r["sigma"] for r in M2}):
        R = [r for r in M2 if r["sigma"] == s]
        e, E = md([et(r) for r in R if r["E"] < .5]), mE(R, lambda r: r["E"])
        print(f"   m2 s={s}: eth={F(e)} E={F(E)} {a4(z, E)} f={N(R, lambda r: r['E'] >= .5)}")
        if p == "f2" and s == .01:
          H["iii"].append((e is not None and e > .01 and a4(z, E) == "LOSS", c))
        for mu in sorted({r["mu"] for r in M3}):
          R = [r for r in M3 if r["sigma"] == s and r["mu"] == mu]
          e, Ec = md([et(r) for r in R]), mE(R, lambda r: r["colloc_E"])
          Ej = mE(R, lambda r: r["joint_E"])
          print(f"   m3 mu={mu} s={s}: eth={F(e)} colloc_E={F(Ec)} {a4(z, Ec)} joint_E={F(Ej)} {a4(z, Ej)}")
          H["ii"].append((e < .01 and a4(z, Ec) == "PARITY", f"{c} mu={mu} s={s}"))
  i = H["i"]
  r = dict(i=all(.8 <= v <= 1.2 for v in i), ii=all(x for x, _ in H["ii"]),
      iii=all(x for x, _ in H["iii"]), iv=max(H["iv"]) > .1)
  print(f"== H-ES4 (i) E0 slopes f1+ET n={len(i)} min={min(i):.3f} max={max(i):.3f}")
  for q in ("ii", "iii"):
    print(f"   ({q}) pass {sum(x for x, _ in H[q])}/{len(H[q])}; fail: {[c for x, c in H[q] if not x]}")
  print(f"   (iv) max f2 neg eth={max(H['iv']):.3e}; rule:", r)

es2()
es4()
