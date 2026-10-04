"""EQ1 summary (plan 5, 10/A-18, 11/A-19): numbers only, reads raw JSON via summarize_eq1_lib."""
import math, sys
from collections import Counter as Cn
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from summarize_eq1_lib import R, RN, NV, RANKS, DEF, A, AD, B, C, mm, fr, base, cells, sign, f, hq4_budget, A0, ck, ratio_floor  # noqa
L = []
o = lambda *s: L.append(" ".join(map(str, s)))
a0, c0, d0 = base(A), base(C), base(AD)
o("rec a(rank N)", len(A), "a(rank<N, rerun)", len(AD), "b", len(B), "c", len(C))
o("== rank G (SVD, 1e-10*smax), part a cells [gen, n, K, rank, N]:", RANKS)
o("  rank G<N (excluded from H-Q1, dist vs c_R):", sorted(DEF))
o("== H-Q1 (a: K>=N, rank G=N, no reg) share dist<=1e-6")
for q in ("gd_own", "gd_common", "adam"):
    o(" ", q, *(f"{v}:{fr([r['dist'] <= 1e-6 for r in a0 if r['V'] == v and r['optimizer'] == q])}" for v in RN + ("nodes",)))
o("  nodes E/E_lsq (rule 7, E_lsq>=1e-13):", ratio_floor([r for r in a0 if r["V"] == "nodes"]))
o("  stop a:", dict(Cn(r["S"] for r in a0)), "c:", dict(Cn(r["S"] for r in c0)),
  f"| a recs rank N: base {len(a0)} + eta!=.9 {sum(r.get('eta_factor', .9) != .9 and not r.get('budget_doubled') for r in A)}"
  f" + doubled {sum(bool(r.get('budget_doubled')) for r in A)} = {len(A)}"
  f" | EQ1-a-n*.json recs in rank G<N cells {sum(ck(r) in DEF for r in A0)}"
  f" | not_reached doubles (a, all cells) {sum(r.get('doubled_for') == 'not_reached' for r in A0)}")
o("== a, rank G<N cells: share dist(c_R)<=1e-6 | med dist to c_min")
for q in ("gd_own", "gd_common", "adam"):
    rq = [r for r in d0 if r["optimizer"] == q]
    o(" ", q, *(f"{v}:{fr([r['dist'] <= 1e-6 for r in rq if r['V'] == v])}" for v in RN),
      "| dist c_min:", *(f"{v} {mm([r['dist_cmin'] for r in rq if r['V'] == v])}" for v in RN[1:3]))
o("== H-Q2")
lm = {}
for r in A + AD:
    lm.setdefault((r["generator"], r["n"], r["K"]), {})[r["V"]] = r["lm"]
for k in sorted(lm):
    d = lm[k]
    o(f"  (a) {k}: interp/theta={d['interp'] / d['theta']:.3f} theta={f(d['theta'])} coef={f(d['coef'])}")
ok = asc = nn = tot = okc = 0
for c in cells([r for r in a0 if r["optimizer"] == "gd_common"], lambda r: r["V"]).values():
    tot += 1
    kc = {v: math.inf if c[v]["k_tol"] is None else c[v]["k_tol"] for v in RN}   # m-3: undefined k_tol censored
    okc += all((kc[u] - kc[v]) * (c[u]["lm"] - c[v]["lm"]) < 0 for i, u in enumerate(RN) for v in RN[i + 1:]
               if abs(c[u]["lm"] - c[v]["lm"]) > 1e-12 * c[u]["lm"] and not kc[u] == kc[v] == math.inf)
    if any(c[v]["k_tol"] is None for v in RN):
        nn += 1
        continue
    s = [(c[u]["k_tol"] - c[v]["k_tol"]) * (c[u]["lm"] - c[v]["lm"])
         for i, u in enumerate(RN) for v in RN[i + 1:] if abs(c[u]["lm"] - c[v]["lm"]) > 1e-12 * c[u]["lm"]]
    ok, asc = ok + all(z < 0 for z in s), asc + all(z > 0 for z in s)
o(f"  (b) GD-common cells {tot}: k_tol desc in lmax {ok}, asc in lmax {asc}, some k_tol None {nn}; censored (None=inf) desc {okc}/{tot}")
for q in (1.05, .95):
    rs = [r for r in A + AD if r["eta_factor"] == q and not r["budget_doubled"]]
    o(f"  (c) eta {q}:", dict(Cn(r["S"] for r in rs)), "dist<=1e-6", fr([r["dist"] <= 1e-6 for r in rs]))
o("== H-Q3 sign tests on E: 1st=coef, 2nd=nodal")
Da = cells([r for r in a0 if r["sigma"] > 0], lambda r: r["V"])
Dc = cells(c0, lambda r: r["V"])
Db = cells(B, lambda r: (r["V"], r["reg"]) if r["reg"] == "none" or r["mu_selected"] else None)
for v in NV:
    o(f"  {v}: a sigma>0:", sign(Da, "coef", v), "| c K<N:", sign(Dc, "coef", v))
    o(f"  {v}: b none:", sign(Db, ("coef", "none"), (v, "none")), "| b l2:", sign(Db, ("coef", "l2"), (v, "l2")),
      "| b Dv vs |c|^2:", sign(Db, ("coef", "l2"), (v, "Dv")))
    o(f"  {v}: b Dv(boundary row) vs D1c:", sign(Db, ("coef", "D1c"), (v, "Dv")), "| b D1v vs D1c:", sign(Db, ("coef", "D1c"), (v, "D1v")),
      *(["| b D2v vs D2c:", sign(Db, ("coef", "D2c"), (v, "D2v"))] if v in ("theta", "interp") else []))
o("  b coef: D1c vs |c|^2:", sign(Db, ("coef", "l2"), ("coef", "D1c")), "| D2c vs |c|^2:", sign(Db, ("coef", "l2"), ("coef", "D2c")))
o("== c (K=0.5N): dist vs implicit limit (A: c_R; B: c_R+Lam P_ker v0); coef: c_R=c_min")
for q in ("gd_own", "adam"):
    for md in ("A", "B"):
        rs = [r for r in c0 if r["optimizer"] == q and r["init_mode"] == md]
        o(f"  {q} {md}:", *(f"{v}:{fr([r['dist'] <= 1e-6 for r in rs if r['V'] == v])}" for v in RN + ("nodes",)),
          "dist", mm([r["dist"] for r in rs]))
for n in (5, 10, 20):
    rs = [r for r in c0 if r["optimizer"] == "gd_own" and r["n"] == n and r["init_mode"] == "A"]
    o(f"  gd_own A n={n}: dist {mm([r['dist'] for r in rs])} stop {dict(Cn(r['S'] for r in rs))}")
o("  B: dist to c_R (no ker term):", mm([r["dist_cR"] for r in c0 if r["init_mode"] == "B"]))
dp = [r["dist_pair"] for r in B if "dist_pair" in r]
o("  b dist_pair<=1e-10:", fr([x <= 1e-10 for x in dp]), mm(dp))
for Dk in ("I", "diff"):
    ct = [r for r in B if "ctrl_dist" in r and r["D_kind"] == Dk]
    o(f"  b GD ctrl D={Dk}: ctrl_dist<=1e-6 {fr([r['ctrl_dist'] <= 1e-6 for r in ct])}",
      dict(Cn(r["S"] for r in ct)), "ctrl_dist", mm([r["ctrl_dist"] for r in ct]))
hq4_budget(o, a0 + d0 + c0)   # A-19: H-Q4 includes rank G<N reruns
bad = [r for r in A + AD + B + C if not all(isinstance(r.get(k), float) and math.isfinite(r[k]) for k in ("E", "dist"))]
o("== errors: nonfinite", len(bad), "| diverged eta.9/adam:", sum(r["S"] == "diverged" for r in a0 + c0 + d0))
(R / "EQ1-summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
