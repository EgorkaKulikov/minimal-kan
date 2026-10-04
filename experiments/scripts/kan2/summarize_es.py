"""Summary numbers for reports/results-ES1-ES3.md, read only from raw/*.json (provenance printed).

python summarize_es.py > raw/ES-summary.txt
"""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import json, math, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es_common as C  # noqa: E402

RAW = _P.RAW
MACH = 1e-13


def load(name):
    return json.loads((RAW / name).read_text())["records"]


def key1(r):
    return f"{r['f']},{r['eps']:g},{r['N']},{r['grid']},{r['scheme']},{r['gen']}"


def fin(v):
    return v is not None and math.isfinite(v)


print("# ES summary (from raw/ES1-bl-a.json, raw/ES1-bl-b.json, raw/ES3-odes.json)")
E1 = {}
for part in ("a", "b"):
    rs = load(f"ES1-bl-{part}.json")
    c = Counter(r["status"] for r in rs)
    print(f"ES1-bl-{part}.json: cells={len(rs)} {dict(c)}")
    for r in rs:
        E1[key1(r)] = (f"ES1-bl-{part}.json", r)

# errors: q*h_max with q = 2/eps (EP second exponent)
qh_err, qh_ok = [], []
for k, (fn, r) in E1.items():
    if r["gen"] != "EP":
        continue
    x = C.grid(r["grid"], r["N"], r["eps"])
    qh = 2 / r["eps"] * float((x[1:] - x[:-1]).max())
    (qh_err if r["status"] != "ok" else qh_ok).append(qh)
reasons = Counter(r.get("error", "") for _, r in E1.values() if r["status"] != "ok")
print("ES1 error reasons:", dict(reasons))
qh_err = qh_err or [float('nan')]  # r2: no EP errors after fix
print(f"ES1 EP q*h_max: errors min={min(qh_err):.0f} max={max(qh_err):.0f} n={len(qh_err)}; "
      f"ok max={max(qh_ok):.0f} n={len(qh_ok)}")
cfg = sorted({(r["grid"], r["N"]) for _, r in E1.values() if r["status"] != "ok"})
print("ES1 error configs (eps=1e-4):", cfg)

# ok cells with non-finite E_layer (excluded from the decomposition)
nf = [(fn, k) for k, (fn, r) in E1.items() if r["status"] == "ok" and not fin(r.get("E_layer"))]
print("ES1 ok cells with non-finite E_layer:", nf)

# H-ES1 failures
print("H-ES1 non-WIN cells (f2, E_layer B vs TE, eps*N<=1):")
for k, (fn, r) in sorted(E1.items()):
    if r["f"] != "f2" or r["gen"] != "TE" or r["scheme"] not in ("quarter", "node04") \
            or r["eps"] * r["N"] > 1 or r["status"] != "ok":
        continue
    b = E1[k[: k.rfind(",")] + ",B"][1]
    ratio = b["E_layer"] / r["E_layer"]
    if ratio < 2:
        print(f"  {fn}:{k}.E_layer={r['E_layer']:.2e} E0_layer={r['E0_layer']:.2e} "
              f"cond={'inf' if r['cond'] is None else format(r['cond'], '.1e')} | B.E_layer={b['E_layer']:.2e} ratio={ratio:.2f}")

# f1 identity (TE)
te = [(r["E"], fn, k) for k, (fn, r) in E1.items() if r["f"] == "f1" and r["gen"] == "TE"
      and r["status"] == "ok"]
m = max(te)
print(f"ES1 f1 TE identity: n={len(te)} max E={m[0]:.2e} at {m[1]}:{m[2]}; n(E>=1e-13)="
      f"{sum(e >= MACH for e, _, _ in te)}")

# collocation vs best approximation: E/E0 > 10
print("ES1 E/E0>10 and E_layer/E0_layer>10, counts by gen (ok cells, both errors >= 1e-13):")
for g in ("B", "TE", "EP", "CB3", "CHEB"):
    rs = [(fn, r) for fn, r in E1.values() if r["gen"] == g and r["status"] == "ok"]
    n = lambda a, b: sum(1 for _, r in rs if min(r[a], r[b]) >= MACH and r[a] / r[b] > 10)
    print(f"  {g}: n={len(rs)} E/E0>10: {n('E', 'E0')} E_layer/E0_layer>10: "
          f"{n('E_layer', 'E0_layer')}")
B = [(fn, r) for fn, r in E1.values() if r["gen"] == "B" and r["status"] == "ok"]
for sc in ("quarter", "mid", "node04"):
    for eps in (0.1, 0.01, 0.001, 0.0001):
        sub = [r for _, r in B if r["scheme"] == sc and r["eps"] == eps]
        hit = [r for r in sub if r["E"] / r["E0"] > 10]
        rmax = max(r["E"] / r["E0"] for r in sub)
        print(f"  B {sc} eps={eps:g}: E/E0>10 in {len(hit)}/{len(sub)}; max E/E0={rmax:.1f}")
w = max(B, key=lambda p: p[1]["E"] / p[1]["E0"])
print(f"  B worst: {w[0]}:{key1(w[1])} E={w[1]['E']:.2e} E0={w[1]['E0']:.2e}")

# ES3
R3 = load("ES3-odes.json")
print(f"ES3-odes.json: cells={len(R3)} {dict(Counter(r['status'] for r in R3))}")
k3 = lambda r: f"{r['problem']},{r['eps']},{r['N']},{r['grid']},{r['gen']}"
for pid, g in (("a", "H"), ("b", "ET"), ("c", "T3")):
    rs = [r for r in R3 if r["problem"] == pid and r["gen"] == g]
    m = max(rs, key=lambda r: r["E"])
    print(f"H-ES3.1 {pid}/{g}: n={len(rs)} max E={m['E']:.2e} at ES3-odes.json:{k3(m)}; "
          f"n(E>=1e-13)={sum(r['E'] >= MACH for r in rs)}; max E_d2={max(r['E_d2'] for r in rs):.2e}")
idx = {(r["problem"], r["eps"], r["N"], r["grid"], r["gen"]): r for r in R3}
for pid, pairs in (("d", (("B", "T1"), ("T1", "T3"), ("B", "T3"))), ("c", (("B", "T1"),))):
    for N in (8, 16, 32, 64):
        s = []
        for p, q in pairs:
            a, b = idx[(pid, None, N, "uniform", p)]["E"], idx[(pid, None, N, "uniform", q)]["E"]
            s.append(f"{p}->{q}: {a:.2e}/{b:.2e}=" + ("mach" if min(a, b) < MACH else f"{a / b:.2f}"))
        print(f"ES3 {pid} N={N}: " + "; ".join(s))
print("ES3 E/E0>10 (both >= 1e-13):")
for r in R3:
    if min(r["E"], r["E0"]) >= MACH and r["E"] / r["E0"] > 10:
        print(f"  ES3-odes.json:{k3(r)} E={r['E']:.2e} E0={r['E0']:.2e} ratio={r['E'] / r['E0']:.0f}")
ex = [k3(r) for r in R3 if r.get("exist_ok") is False]
print("ES3 exist_ok=False cells:", ex)
