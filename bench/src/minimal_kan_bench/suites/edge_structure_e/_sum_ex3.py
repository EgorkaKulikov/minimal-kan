"""EX3 run summary (former ex3_extended.py without --probe, and the EX3 section of summarize_ex.py):
D^ext on the stored first-layer edges of the EX3 reruns; per cell median [Q1, Q3] over seeds with
E<=1e-3 (main, A-46) / E<=1e-2 (descriptive); rule H-EC3y; E of every rerun vs the EC3 record of the
same (target, arch, variant, seed) ('E vs EC3-*.json: equal / differ')."""
from __future__ import annotations

import numpy as np

from . import _ex3_lib as X

FILT = 1e-2


def q3(z):
    a = np.percentile(z, [25, 50, 75])
    return float(a[1]), f"{a[1]:.2e} [{a[0]:.2e}, {a[2]:.2e}]"


def summarise(files, ec3_E):
    """files: [(json name, [records with 'edges'])] of the EX3 reruns, sorted by name;
    ec3_E: {(target, arch, variant): {seed: E}} of the EC3 run."""
    L, me, ms = X.calib()
    P = L.append
    L.insert(0, f"# EX3 extended measure (EX3 run); 201 pts/input; theta_D={X.TH}, main filter E<=1e-3 (A-46), "
                f"E<={FILT} descriptive")
    P(f"calibration: exact max {me:.1e}, synthetic D max {ms:.1e} (<1e-12): {'OK' if max(me, ms) < 1e-12 else 'FAIL'}")
    recs, miss = [], []
    P(f"## per seed ({len(files)} json): E, D_json (2001), D_plan201, D_S, D^ext, S*, D^ext_all, ratio (iii) [var seed]")
    for _, rs in files:
        for r in rs:
            if r.get("status") != "ok" or not r.get("edges_key"):
                continue
            if r.get("edges") is None:
                miss.append(r["edges_key"])
                continue
            a, tg, ak, v = np.asarray(r["edges"], float), r["target"], r["arch_key"], r["variant"]
            Ds = {k: X.Dfam(a, S) for k, S in X.FAM[tg].items()}
            s_ = min(Ds, key=Ds.get)
            d2 = min(X.Dfam(a, X.fams(tg)[s]) for s in X.PLAN[(tg, ak)])
            e0 = ec3_E.get((tg, ak, v), {}).get(r["seed"])
            c = dict(tg=tg, arch=ak, var=v, seed=r["seed"], E=r["E"], ok=r["E"] <= FILT, ok3=r["E"] <= 1e-3, D=r["D"],
                     D201=d2, Ds=Ds, Dext=Ds[s_], S=s_, Dall=X.Dall(a, X.FAM[tg]), Eeq=None if e0 is None else e0 == r["E"])
            c["line"] = (f"{tg} {ak} E={r['E']:.2e} D_json={r['D']:.2e} D_plan201={d2:.2e} | "
                         + " ".join(f"{k} {x:.1e}" for k, x in Ds.items())
                         + f" | D^ext {Ds[s_]:.1e} S*={s_}{' (t not checked)' if s_ == 'PK' else ''} D^ext_all {c['Dall']:.1e}"
                         f" ratio {X.alien(X.FAM[tg][s_]) / Ds[s_]:.0f}")
            recs.append(c)
            P(c["line"] + f" [{v} s{r['seed']}{'' if c['ok'] else ' filtered'}]")
    neq = [c["seed"] for c in recs if c["Eeq"] is False]
    viol = sum(c["Dext"] > c["D201"] + 1e-12 for c in recs)
    rel = max((abs(c["D201"] / c["D"] - 1) for c in recs), default=float("nan"))
    P(f"edges missing {len(miss)}; E vs EC3-*.json: equal {sum(c['Eeq'] is True for c in recs)}, differ {len(neq)}, no EC3 seed "
      f"{sum(c['Eeq'] is None for c in recs)}; D_plan201 vs D_json max rel {rel:.1e}; D^ext>D_plan201: {viol}")
    cells, summ = {}, {}
    for c in recs:
        cells.setdefault((c["tg"], c["arch"], c["var"]), []).append(c)
    P("## cells (main E<=1e-3, A-46; E<=1e-2 descriptive): median [Q1,Q3] D^ext, D_json; S*; (iii); status (p6)")
    for key, rs in sorted(cells.items()):
        u, u3 = X.cell(key, rs, "ok", q3), X.cell(key, rs, "ok3", q3)
        u.update(n_ok_1e3=u3["n_ok"], status_1e3=u3["status"], main_1e3=u3, status_final=X.combine(u["status"], u3["status"]))
        summ["/".join(key)] = u
        P(f"{'/'.join(key)}: n {len(rs)}, E<=1e-3: ok {u3['n_ok']};{u3['txt']} -> {u3['status']}; E<=1e-2 ({X.NOTE}; "
          f"numbers only, A-47 n3): ok {u['n_ok']};{u['txt']}"
          f" => {u['status_final']}")
    H, UT, nt = X.verdict(summ)
    P(f"H-EC3y: {H} (A-43 b, A-46: testable cells {nt} of {len(summ)}; untestable {UT})")
    P("A-43/A-46: (a) between thresholds -> not determined; (b) confirm: all testable support, >=2; refute: any; (c) aliens: "
      "min over S*; (d) D2^ext not computed; A-46: main verdict on E<=1e-3, E<=1e-2 descriptive")
    doc = dict(records=recs, cells=summ, H=H, missing=miss, E_differ=neq)
    ex = ["## EX3 H-EC3y: %s" % H]
    for k, u in summ.items():
        ex.append("  %s: E<=1e-3 ok %s/%s -> %s; E<=1e-2 (descriptive, numbers only, A-46, A-47 n3): ok %s;%s" % (
            k, u.get("n_ok_1e3"), u["n"], u.get("status_final", u["status"]), u["n_ok"], u.get("txt", "")))
    return "\n".join(L) + "\n", doc, ex, dict(H=H, testable=nt, untestable=UT, equal_E=sum(c["Eeq"] is True for c in recs),
                                             differ_E=len(neq), n=len(recs))
