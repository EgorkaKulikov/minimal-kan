"""EC3 summary (plan EC-p3/-p5 v4; A-27, A-31): raw/EC3-*.json -> EC3-summary.txt."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json
import math
import re
from pathlib import Path
from statistics import median

R = _P.RAW
T1, T2, TG, VD = 1e-3, 1e-2, ("sep", "sepE", "comp"), ("spec+0.05", "spec-0.05")
VO = ("spec", "spec+0.05", "spec-0.05", "B", "CB3", "CHEB", "RBF", "oracle")
C, X, out = {}, {}, []
P = out.append
for f in sorted(R.glob("EC3-[!.]*[!p].json")):
    d = json.loads(f.read_text())
    for r in d["records"]:
        (X if d["part"] in ("init", "lsq21") else C).setdefault((r["target"], r["arch_key"], r["variant"]), []).append(r)
fin = lambda x: type(x) in (int, float) and math.isfinite(x)
ok = lambda r, t: fin(r["E"]) and r["E"] <= t
md = lambda v: f"{median(v):.2e}" if v else "-"
key = lambda k: ((*TG, "add").index(k[0]), k[1], VO.index(k[2]))
g = lambda f, s: [r[f] for r in s if fin(r.get(f))]
iii = lambda k: bool(g("D_init", C[k])) and median(g("D_init", C[k])) > 0.1
rc = dict(re.findall(r"PART (EC3_\S+) rc=(\d+)", (R / "logs/ec-all.log").read_text())) if (R / "logs/ec-all.log").exists() else {}
A = [r for v in C.values() for r in v]
P(f"# EC3 summary (plan EC-p3/-p5 v4; A-27, A-31). log parts {len(rc)}, rc!=0: {[k for k, v in rc.items() if v != '0']}")
P(f"integrity: cells {len(C)}, records/cell {sorted({len(v) for v in C.values()})}, seeds 1..10 in all cells "
  f"{all(sorted(r['seed'] for r in v) == list(range(1, 11)) for v in C.values())}; NaN E/D "
  f"{sum(not (fin(r['E']) and fin(r['D'])) for r in A)}; status!=ok {sum(r['status'] != 'ok' for r in A)}; "
  f"n_step_calls!=25 {sum(r["n_step_calls"] != 25 for r in A)}; deterministic {sum(map(len, X.values()))}")
P("cell | ok@1e-3 ok@1e-2 | medE minE | medD(all) medD(ok2) | med q(ok2) | med D_2(ok2) | med D_init | S* A/Q/P(all) | t_unch dead")
for k in sorted(C, key=key):
    v = C[k]
    o = [r for r in v if ok(r, T2)]
    P(f"{'/'.join(k)} | {sum(ok(r, T1) for r in v)} {len(o)} | {md(g('E', v))} {min(g('E', v)):.2e} | "
      f"{md(g('D', v))} {md(g('D', o))} | {md(g('q', o))} | {md(g('D_2', o))} | {md(g('D_init', v))} | "
      f"{'/'.join(str(sum(r['S_star'] == s for r in v)) for s in 'AQP')} | "
      f"{sum(bool(r['t_unchecked']) for r in v)} {sum(bool(r['dead_input']) for r in v)}")
P("controls (no verdict): spec = theta* upper bound, oracle, CB3, CHEB, RBF")
P(f"calib (i): max D on exact structures (init spec-i) {max(r['D'] for k, v in X.items() if k[2] == 'spec-i' for r in v):.1e}")
P(f"calib (iii): cells (spec+-0.05, B) with median D_init<=0.1: {['/'.join(k) for k in sorted(C, key=key) if k[2] in VD + ('B',) and not iii(k)]}")
for t, lab in ((T1, "main E<=1e-3"), (T2, "SECONDARY E<=1e-2, threshold declared after probe (A-31)")):
    P(f"## H-EC3a [{lab}]")
    va = []
    for tg in TG:
        for v in VD:
            k = (tg, "221", v)
            D = [r["D"] for r in C[k] if ok(r, t)]
            st = "not testable" if len(D) < 5 or not iii(k) else ("holds" if median(D) <= 1e-2 else "fails")
            va.append(st)
            P(f"a {tg}/221/{v}: n_ok {len(D)}, (iii) {iii(k)}, medD {md(D)} -> {st}")
    P(f"H-EC3a [{lab}]: testable {sum(s != 'not testable' for s in va)}/6, fails {va.count('fails')}, holds {va.count('holds')}")
    P(f"## H-EC3b [{lab}] (pairs ok at both, S*!=P; floor: med q_B of ok B)")
    vs = []
    for tg in TG:
        for a in ("221", "241"):
            B = {r["seed"]: r for r in C[(tg, a, "B")]}
            qB = [r["q"] for r in B.values() if ok(r, t)]
            for v in VD:
                S = {r["seed"]: r for r in C[(tg, a, v)]}
                bo = [s for s in S if ok(S[s], t) and ok(B[s], t)]
                tu = [s for s in bo if "P" in (S[s]["S_star"], B[s]["S_star"])]
                pr = [(S[s]["q"], B[s]["q"]) for s in bo if s not in tu]
                n, w = len(pr), sum(x < y for x, y in pr)
                p = sum(math.comb(n, i) for i in range(w, n + 1)) / 2 ** n if n else math.nan
                rt = median(y for _, y in pr) / median(x for x, _ in pr) if n else math.nan
                if not (iii((tg, a, v)) and iii((tg, a, "B"))):
                    st = "undetermined (iii)"
                elif qB and median(qB) <= 2:
                    st = "control (B floor)"
                elif n < 5:
                    st = "not testable"
                else:
                    st = "WIN" if rt >= 2 and p <= 0.05 else "no WIN"
                vs.append(st)
                P(f"b {tg}/{a}/{v}: ok-both {len(bo)}, t_unch {len(tu)}, pairs {n}, q_spec<q_B {w}, p {p:.3g}, "
                  f"ratio {rt:.3g}, med q_B(ok) {md(qB)} -> {st}")
    P(f"H-EC3b [{lab}]: {'refuted' if 'no WIN' in vs else 'WIN on all testable' if 'WIN' in vs else 'no testable cell'}"
      f" (testable {sum(s in ('WIN', 'no WIN') for s in vs)}/12, WIN {vs.count('WIN')})")
P("## [2,1] LSQ (deterministic, control): target/variant E D q S*")
for k in sorted((k for k in X if k[1] == "21"), key=key):
    r = X[k][0]
    P(f"{k[0]}/{k[2]}: E {r['E']:.2e} D {r['D']:.2e} q {r['q']:.2e} S* {r['S_star']}")
(R / "EC3-summary.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
