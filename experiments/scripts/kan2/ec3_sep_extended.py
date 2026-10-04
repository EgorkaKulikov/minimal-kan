"""EC3 post hoc (A-32), outside the frozen hypotheses: sep, [2,2,1], extended exact
structures (t-edges in span{1, g, 1/g}). No training is run (A-32 step limits).
1) checks whether EC3 JSON records keep edge functions (grid values/coefficients);
2) calibrates the distance d on exact members of span{1,f} and span{1,g,1/g};
3) if edges are not stored, reports the validator's seed-1 numbers
   (reviews/ec3-val/probe-sep.txt, probe2-out.txt) as D_x, D_t, D_t^ext;
4) D_floor and oor_frac facts over all EC3 JSON records (minor findings m-1..m-3).
5) if EC3x-*.npz exist (group ec3x of rerun_ec.sh, run_ec3.py --save-edges): D_x, D_t, D_t^ext per
   seed (min over live edges) for theta*, delta=+-0.05, B; medians and quartiles over seeds.
Run from the repo root: python3 experiments/scripts/kan2/ec3_sep_extended.py"""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import json, math, re
from pathlib import Path
import numpy as np

K2 = _P.REPO
R, V = _P.RAW, _P.RAW / "ec3-val"   # ec3-val: validator probe outputs (seed 1)
OUT = R / "EC3-sep-extended.txt"
L = []
P = L.append

def d(phi, cols):
    phi = np.asarray(phi, float); den = np.linalg.norm(phi - phi.mean())
    A = np.column_stack([np.ones_like(phi)] + list(cols))
    c = np.linalg.lstsq(A, phi, rcond=None)[0]
    return float(np.linalg.norm(phi - A @ c) / den)

P("# EC3 sep extended structures (A-32, post hoc, outside hypotheses); no training")
recs = {fn.stem: json.load(open(fn))["records"] for fn in sorted(R.glob("EC3-*.json"))}
SEPV = ("spec", "spec+0.05", "spec-0.05", "B")
sep = {v: recs[f"EC3-sep_221_{v}"] for v in SEPV}
nonscalar = sorted({(k, type(x).__name__, len(x)) for rs in sep.values() for r in rs
                    for k, x in r.items() if isinstance(x, (list, dict))})
arrays = [t for t in nonscalar if t[2] > 2]
ckpt = sorted(p.name for p in K2.rglob("*EC3*") if p.suffix in (".pt", ".pth", ".npz", ".npy"))
P(f"sep/221 records: {sum(len(v) for v in sep.values())}; non-scalar fields: {nonscalar}")
P(f"edge functions stored in JSON: {'yes' if arrays else 'no'}; EC3 checkpoints: {ckpt or 'none'}")
P("=> JSON EC3-*: edges not stored; seed-1 validator numbers below; all seeds: EC3x-*.npz section at the end")

x = np.linspace(0, math.pi, 2001); t = np.linspace(0, 1, 2001)
f, g = np.sin(2 * x), np.exp(-4 * t)
P(f"calibration d: (0.5+2f) to span{{1,f}} {d(0.5 + 2 * f, [f]):.2e}; "
  f"(1+0.3g+0.7/g) to span{{1,g,1/g}} {d(1 + 0.3 * g + 0.7 / g, [g, 1 / g]):.2e}; "
  f"1/g to span{{1,g}} {d(1 / g, [g]):.3f}")

rx = {}
var = None
for fn in ("probe-sep.txt", "probe2-out.txt"):
    for s in (V / fn).read_text().splitlines():
        if s.startswith("=="):
            m = re.match(r"== sep(?:/(\S+))? seed1(?: theta\*)?", s)
            var = None if not m else (m.group(1) or "spec")
            continue
        if var is None:
            continue
        e = rx.setdefault(var, {"x": {}, "t": {}, "te": {}})
        m = re.search(r"node(\d) x-edge: d\[1,f\] (\S+)", s)
        if m: e["x"][m[1]] = float(m[2])
        m = re.search(r"node(\d) t-edge: d\[1,g\] (\S+)", s)
        if m: e["t"][m[1]] = float(m[2])
        m = re.search(r"node(\d) t: d\[1,g\] (\S+) d\[1,g,1/g\] (\S+).*\| x: d\[1,f\] (\S+)", s)
        if m:
            e["t"][m[1]], e["te"][m[1]], e["x"][m[1]] = float(m[2]), float(m[3]), float(m[4])

def mm(z):
    return (f"min {min(z.values()):.2e} max {max(z.values()):.2e}") if z else "not computed"

P("seed 1 only (one seed); per variant: min over nodes (as in plan D) / max over nodes")
lab = {"spec": "theta*", "spec+0.05": "delta=+0.05", "spec-0.05": "delta=-0.05", "B": "B"}
for v in SEPV:
    e = rx.get(v)
    if not e:
        P(f"  {lab[v]}: not computed by validator"); continue
    dqk = max(min(e["x"].values()), min(e["te"].values())) if e["te"] else None
    P(f"  {lab[v]}: D_x {mm(e['x'])}; D_t[1,g] {mm(e['t'])}; D_t^ext[1,g,1/g] {mm(e['te'])}"
      + (f"; D(Q_K)=max_p min_q {dqk:.2e}" if dqk else ""))
    P(f"    plan D (JSON, seed 1) {next(r['D'] for r in sep[v] if r['seed'] == 1):.4f}")

fl = [r["D_floor"] for rs in recs.values() for r in rs if r.get("D_floor") is not None]
P(f"D_floor over all EC3 records: n={len(fl)} distinct={sorted({round(z, 7) for z in fl})}")
P("oor_frac max over seeds (cells with max>0):")
for k, rs in recs.items():
    o = [r["oor_frac"] for r in rs if r.get("oor_frac") is not None]
    if o and max(o) > 0:
        P(f"  {k[4:]}: {max(o):.4g}")
# 5) A-32 post hoc rerun with stored first-layer edges (group ec3x; run_ec3.py --save-edges)
xg, tgr = np.linspace(0, math.pi, 201), np.linspace(0, 1, 201)
f2, g2 = np.sin(2 * xg), np.exp(-4 * tgr)


def dl(phi, cols):
    """d with the dead-edge rule of ec3_common.dist (RMS of phi - mean < 1e-8 -> None)."""
    phi = np.asarray(phi, float)
    if not np.all(np.isfinite(phi)) or np.linalg.norm(phi - phi.mean()) < 1e-8 * math.sqrt(len(phi)):
        return None
    return d(phi, cols)


def mn(z):
    z = [v for v in z if v is not None]
    return min(z) if z else None


def q3(z):
    z = [v for v in z if v is not None and np.isfinite(v)]
    if not z:
        return "n=0"
    a = np.percentile(z, [25, 50, 75])
    return f"{a[1]:.2e} [{a[0]:.2e}, {a[2]:.2e}] (n={len(z)})"


xs = {v: R / f"EC3x-sep_221_{v}.json" for v in SEPV}
if not sorted(R.glob("EC3x-*.npz")) or not any(q.exists() for q in xs.values()):
    P("EC3x-* (all-seed rerun with stored edges) not found: medians over seeds not computed; "
      "run: bash experiments/scripts/kan2/rerun_ec.sh ec3x")
else:
    P("EC3x post hoc rerun (A-32, all seeds), sep [2,2,1], 201 uniform points per input; per seed: "
      "min over live edges (as plan D); median [Q1, Q3] over seeds")
    P(f"  calibration on 201 points: (0.5+2f) to span{{1,f}} {d(0.5 + 2 * f2, [f2]):.2e}; "
      f"(1+0.3g+0.7/g) to span{{1,g,1/g}} {d(1 + 0.3 * g2 + 0.7 / g2, [g2, 1 / g2]):.2e}")
    for v in SEPV:
        if not xs[v].exists():
            P(f"  {lab[v]}: {xs[v].name} missing")
            continue
        rs = [r for r in json.load(open(xs[v]))["records"] if r.get("status") == "ok" and r.get("edges_key")]
        st, miss, nz = {k: [] for k in ("x", "t", "te", "ext", "D", "E")}, 0, {}
        for r in rs:
            fn = _P.RAW / Path(r["edges_npz"]).name
            if fn not in nz:
                nz[fn] = np.load(fn) if fn.exists() else None
            if nz[fn] is None or r["edges_key"] not in nz[fn].files:
                miss += 1
                continue
            a = nz[fn][r["edges_key"]]                                    # [q, p, i]
            dx = mn([dl(a[q, 0], [f2]) for q in range(a.shape[0])])
            dt = mn([dl(a[q, 1], [g2]) for q in range(a.shape[0])])
            dte = mn([dl(a[q, 1], [g2, 1 / g2]) for q in range(a.shape[0])])
            for k, z in (("x", dx), ("t", dt), ("te", dte), ("D", r.get("D")), ("E", r.get("E")),
                         ("ext", None if dx is None or dte is None else max(dx, dte))):
                st[k].append(z)
        ns = sum(bool(r.get("success")) for r in rs)
        P(f"  {lab[v]}: records {len(rs)} (success {ns}, edges missing {miss})")
        P(f"    D_x[1,f] {q3(st['x'])}; D_t[1,g] {q3(st['t'])}; D_t^ext[1,g,1/g] {q3(st['te'])}")
        P(f"    D^ext=max(D_x, D_t^ext) {q3(st['ext'])}; plan D {q3(st['D'])}; E {q3(st['E'])}")
OUT.write_text("\n".join(L) + "\n")
print("\n".join(L))
