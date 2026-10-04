# -*- coding: utf-8 -*-
"""EX3 (=EC3y; plan EX-p5/-p6, A-41, A-43): D^ext on stored first-layer edges (raw/EC3x-EX3_*.{json,npz}); per cell
median [Q1,Q3] over seeds with E<=1e-3 (main, A-46) / E<=1e-2 (descriptive); rule H-EC3y (p6). --probe: raw/probe/EC3x-EXprobe_* -> EX3-extended-check."""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from ex3_ext_lib import FAM, PLAN, TH, Dfam, Dall, fams, alien, calib
import ex3_rule as RU
K2 = _P.REPO; R = _P.RAW; PRB = "--probe" in sys.argv; FILT = 1e-2
OUT = R / ("probe/EX3-extended-check" if PRB else "EX3-extended")
L, me, ms = calib(); P = L.append
L.insert(0, f"# EX3 extended measure ({'probe check' if PRB else 'EX3 run'}); 201 pts/input; theta_D={TH}, main filter E<=1e-3 (A-46), E<={FILT} descriptive")
P(f"calibration: exact max {me:.1e}, synthetic D max {ms:.1e} (<1e-12): {'OK' if max(me, ms) < 1e-12 else 'FAIL'}")
@lru_cache(None)
def ec3(tg, ak, v):
    fn = R / f"EC3-{tg}_{ak}_{v}.json"
    return {q["seed"]: q["E"] for q in json.load(open(fn))["records"]} if fn.exists() else {}
fs = sorted(R.glob("probe/EC3x-EXprobe_*.json" if PRB else "EC3x-EX3_*.json")); recs, miss, nz = [], [], {}
P(f"## per seed ({len(fs)} json): E, D_json (2001), D_plan201, D_S, D^ext, S*, D^ext_all, ratio (iii) [var seed]")
for fn in fs:
    for r in json.load(open(fn))["records"]:
        if r.get("status") != "ok" or not r.get("edges_key"): continue
        p = _P.RAW / Path(r["edges_npz"]).name
        if p not in nz: nz[p] = np.load(p) if p.exists() else None
        if nz[p] is None or r["edges_key"] not in nz[p].files: miss.append(r["edges_key"]); continue
        a, tg, ak, v = nz[p][r["edges_key"]], r["target"], r["arch_key"], r["variant"]
        Ds = {k: Dfam(a, S) for k, S in FAM[tg].items()}; s_ = min(Ds, key=Ds.get)
        d2 = min(Dfam(a, fams(tg)[s]) for s in PLAN[(tg, ak)]); e0 = ec3(tg, ak, v).get(r["seed"])
        c = dict(tg=tg, arch=ak, var=v, seed=r["seed"], E=r["E"], ok=r["E"] <= FILT, ok3=r["E"] <= 1e-3, D=r["D"],
                 D201=d2, Ds=Ds, Dext=Ds[s_], S=s_, Dall=Dall(a, FAM[tg]), Eeq=None if e0 is None else e0 == r["E"])
        c["line"] = (f"{tg} {ak} E={r['E']:.2e} D_json={r['D']:.2e} D_plan201={d2:.2e} | " + " ".join(f"{k} {x:.1e}" for k, x in Ds.items())
                     + f" | D^ext {Ds[s_]:.1e} S*={s_}{' (t not checked)' if s_ == 'PK' else ''} D^ext_all {c['Dall']:.1e}"
                     f" ratio {alien(FAM[tg][s_]) / Ds[s_]:.0f}")
        recs.append(c); P(c["line"] + f" [{v} s{r['seed']}{'' if c['ok'] else ' filtered'}]")
neq = [c["seed"] for c in recs if c["Eeq"] is False]; viol = sum(c["Dext"] > c["D201"] + 1e-12 for c in recs)
rel = max((abs(c["D201"] / c["D"] - 1) for c in recs), default=float("nan"))
P(f"edges missing {len(miss)}; E vs EC3-*.json: equal {sum(c['Eeq'] is True for c in recs)}, differ {len(neq)}, no EC3 seed "
  f"{sum(c['Eeq'] is None for c in recs)}; D_plan201 vs D_json max rel {rel:.1e}; D^ext>D_plan201: {viol}")
def q3(z):
    a = np.percentile(z, [25, 50, 75]); return float(a[1]), f"{a[1]:.2e} [{a[0]:.2e}, {a[2]:.2e}]"
cells, summ = {}, {}
for c in recs: cells.setdefault((c["tg"], c["arch"], c["var"]), []).append(c)
P("## cells (main E<=1e-3, A-46; E<=1e-2 descriptive): median [Q1,Q3] D^ext, D_json; S*; (iii); status (p6)")
for key, rs in sorted(cells.items()):
    u, u3 = RU.cell(key, rs, "ok", q3), RU.cell(key, rs, "ok3", q3)
    u.update(n_ok_1e3=u3["n_ok"], status_1e3=u3["status"], main_1e3=u3, status_final=RU.combine(u["status"], u3["status"]))
    summ["/".join(key)] = u
    P(f"{'/'.join(key)}: n {len(rs)}, E<=1e-3: ok {u3['n_ok']};{u3['txt']} -> {u3['status']}; E<=1e-2 ({RU.NOTE}; numbers only, A-47 n3): ok {u['n_ok']};{u['txt']}"
      f" => {u['status_final']}")
H, UT, nt = RU.verdict(summ)
P(f"H-EC3y: {H} (A-43 b, A-46: testable cells {nt} of {len(summ)}; untestable {UT})")
P("A-43/A-46: (a) between thresholds -> not determined; (b) confirm: all testable support, >=2; refute: any; (c) aliens: "
  "min over S*; (d) D2^ext not computed; A-46: main verdict on E<=1e-3, E<=1e-2 descriptive")
if PRB:
    pl = (R / "probe/EX3-probe.txt").read_text(encoding="utf-8").splitlines(); ln = [c["line"] for c in recs]
    P(f"## check vs EX3-probe.txt: L2-L22 identical: {pl[1:22] == L[1:22]}; " + "; ".join(
        f"L{i + 1} {'match' if pl[i] in ln else 'DIFFERS'}" for i in range(23, len(pl))))
Path(f"{OUT}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
json.dump(dict(records=recs, cells=summ, H=H, missing=miss, E_differ=neq), open(f"{OUT}.json", "w"), indent=1)
print("\n".join(L)); sys.exit(1 if neq else 0)
