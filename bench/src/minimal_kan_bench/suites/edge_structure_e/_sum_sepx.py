"""EC3 sep extended structures (former experiments/kan2/scripts/ec3_sep_extended.py, A-32, post hoc,
outside the frozen hypotheses): t-edges in span{1, g, 1/g}; seed-1 validator numbers (ec3-val probe
texts); D_floor / oor_frac facts over the EC3 records; per-seed D_x, D_t, D_t^ext on the EC3x reruns."""
from __future__ import annotations

import math
import os
import re

import numpy as np

SEPV = ("spec", "spec+0.05", "spec-0.05", "B")
LAB = {"spec": "theta*", "spec+0.05": "delta=+0.05", "spec-0.05": "delta=-0.05", "B": "B"}


def d(phi, cols):
    phi = np.asarray(phi, float)
    den = np.linalg.norm(phi - phi.mean())
    A = np.column_stack([np.ones_like(phi)] + list(cols))
    c = np.linalg.lstsq(A, phi, rcond=None)[0]
    return float(np.linalg.norm(phi - A @ c) / den)


def dl(phi, cols):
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


def _validator(vdir):
    rx, var = {}, None
    for fn in ("probe-sep.txt", "probe2-out.txt"):
        with open(os.path.join(vdir, fn), encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        for s in lines:
            if s.startswith("=="):
                m = re.match(r"== sep(?:/(\S+))? seed1(?: theta\*)?", s)
                var = None if not m else (m.group(1) or "spec")
                continue
            if var is None:
                continue
            e = rx.setdefault(var, {"x": {}, "t": {}, "te": {}})
            m = re.search(r"node(\d) x-edge: d\[1,f\] (\S+)", s)
            if m:
                e["x"][m[1]] = float(m[2])
            m = re.search(r"node(\d) t-edge: d\[1,g\] (\S+)", s)
            if m:
                e["t"][m[1]] = float(m[2])
            m = re.search(r"node(\d) t: d\[1,g\] (\S+) d\[1,g,1/g\] (\S+).*\| x: d\[1,f\] (\S+)", s)
            if m:
                e["t"][m[1]], e["te"][m[1]], e["x"][m[1]] = float(m[2]), float(m[3]), float(m[4])
    return rx


def summarise(recs, ec3x, ckpt, vdir):
    """recs: {former stem 'EC3-<part>': [records]} (EC3 run, sorted stems); ec3x: {variant: [records with
    'edges']} of the EC3x rerun; ckpt: names of the EC3x .npz files; vdir: ec3-val directory."""
    L = []
    P = L.append
    P("# EC3 sep extended structures (A-32, post hoc, outside hypotheses); no training")
    sep = {v: recs[f"EC3-sep_221_{v}"] for v in SEPV}
    nonscalar = sorted({(k, type(x).__name__, len(x)) for rs in sep.values() for r in rs
                        for k, x in r.items() if isinstance(x, (list, dict))})
    arrays = [t for t in nonscalar if t[2] > 2]
    P(f"sep/221 records: {sum(len(v) for v in sep.values())}; non-scalar fields: {nonscalar}")
    P(f"edge functions stored in JSON: {'yes' if arrays else 'no'}; EC3 checkpoints: {ckpt or 'none'}")
    P("=> JSON EC3-*: edges not stored; seed-1 validator numbers below; all seeds: EC3x-*.npz section at the end")
    x = np.linspace(0, math.pi, 2001)
    t = np.linspace(0, 1, 2001)
    f, g = np.sin(2 * x), np.exp(-4 * t)
    P(f"calibration d: (0.5+2f) to span{{1,f}} {d(0.5 + 2 * f, [f]):.2e}; "
      f"(1+0.3g+0.7/g) to span{{1,g,1/g}} {d(1 + 0.3 * g + 0.7 / g, [g, 1 / g]):.2e}; "
      f"1/g to span{{1,g}} {d(1 / g, [g]):.3f}")
    rx = _validator(vdir)

    def mm(z):
        return (f"min {min(z.values()):.2e} max {max(z.values()):.2e}") if z else "not computed"

    P("seed 1 only (one seed); per variant: min over nodes (as in plan D) / max over nodes")
    for v in SEPV:
        e = rx.get(v)
        if not e:
            P(f"  {LAB[v]}: not computed by validator")
            continue
        dqk = max(min(e["x"].values()), min(e["te"].values())) if e["te"] else None
        P(f"  {LAB[v]}: D_x {mm(e['x'])}; D_t[1,g] {mm(e['t'])}; D_t^ext[1,g,1/g] {mm(e['te'])}"
          + (f"; D(Q_K)=max_p min_q {dqk:.2e}" if dqk else ""))
        P(f"    plan D (JSON, seed 1) {next(r['D'] for r in sep[v] if r['seed'] == 1):.4f}")
    fl = [r["D_floor"] for rs in recs.values() for r in rs if r.get("D_floor") is not None]
    P(f"D_floor over all EC3 records: n={len(fl)} distinct={sorted({round(z, 7) for z in fl})}")
    P("oor_frac max over seeds (cells with max>0):")
    for k, rs in recs.items():
        o = [r["oor_frac"] for r in rs if r.get("oor_frac") is not None]
        if o and max(o) > 0:
            P(f"  {k[4:]}: {max(o):.4g}")
    xg, tgr = np.linspace(0, math.pi, 201), np.linspace(0, 1, 201)
    f2, g2 = np.sin(2 * xg), np.exp(-4 * tgr)
    out = {}
    if not ec3x:
        P("EC3x-* (all-seed rerun with stored edges) not found: medians over seeds not computed; "
          "run: mkbench run experiments/target-structure-in-edges (EC3x part)")
        return "\n".join(L) + "\n", out
    P("EC3x post hoc rerun (A-32, all seeds), sep [2,2,1], 201 uniform points per input; per seed: "
      "min over live edges (as plan D); median [Q1, Q3] over seeds")
    P(f"  calibration on 201 points: (0.5+2f) to span{{1,f}} {d(0.5 + 2 * f2, [f2]):.2e}; "
      f"(1+0.3g+0.7/g) to span{{1,g,1/g}} {d(1 + 0.3 * g2 + 0.7 / g2, [g2, 1 / g2]):.2e}")
    for v in SEPV:
        if v not in ec3x:
            P(f"  {LAB[v]}: EC3x-sep_221_{v}.json missing")
            continue
        rs = [r for r in ec3x[v] if r.get("status") == "ok" and r.get("edges_key")]
        st, miss = {k: [] for k in ("x", "t", "te", "ext", "D", "E")}, 0
        for r in rs:
            if r.get("edges") is None:
                miss += 1
                continue
            a = np.asarray(r["edges"], float)
            dx = mn([dl(a[q, 0], [f2]) for q in range(a.shape[0])])
            dt = mn([dl(a[q, 1], [g2]) for q in range(a.shape[0])])
            dte = mn([dl(a[q, 1], [g2, 1 / g2]) for q in range(a.shape[0])])
            for k, z in (("x", dx), ("t", dt), ("te", dte), ("D", r.get("D")), ("E", r.get("E")),
                         ("ext", None if dx is None or dte is None else max(dx, dte))):
                st[k].append(z)
        ns = sum(bool(r.get("success")) for r in rs)
        out[v] = {k: [None if z is None else float(z) for z in zs] for k, zs in st.items()}
        P(f"  {LAB[v]}: records {len(rs)} (success {ns}, edges missing {miss})")
        P(f"    D_x[1,f] {q3(st['x'])}; D_t[1,g] {q3(st['t'])}; D_t^ext[1,g,1/g] {q3(st['te'])}")
        P(f"    D^ext=max(D_x, D_t^ext) {q3(st['ext'])}; plan D {q3(st['D'])}; E {q3(st['E'])}")
    return "\n".join(L) + "\n", out
