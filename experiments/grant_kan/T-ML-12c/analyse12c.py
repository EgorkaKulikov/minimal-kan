"""Analysis of protocol T-ML-12c-p2 §5 with the p3/p4 amendments (written BEFORE any timing run; p2 B3, p3, p4).

p4: the primary statistic stays the per-layer minimum of wall time; the same rule is also applied to the
process_time minimum and to the wall median (sensitivity, M1; differences are printed, the outcome rule is
unchanged); > 20 % noisy class-C cell blocks in the main mode -> HC-train/HC-inf 'not tested due to load'
(M3); curve K dropped as noisy are printed with the K* bound they imply (m6).

p3 (load-robust): costs are per-layer MINIMA of perf_counter (L2); r of a cell uses only the layers of that
cell's own block (L1, same load); the crossover K* uses the curve blocks; only valid (not noisy, L3) final
attempts of protocol-p3 records are read. Everything below (rival, exclusions, Holm, thresholds) is p2.

Inputs: time12c.jsonl (valid records, main mode 1 thread float64) and T-ML-12 L full-analysis.json.
Per class-C target (c_*) at the hypothesis tolerance eps_H:
  phi_hat cell: node P_phi (None -> phi not reached -> cell excluded, no sign);
  rival = the cheapest global base {cheb, fourier, fourier_per, rbf} that reached eps_H at its own node;
  cost(cheb) = min(cheb_loop, cheb_vec) at its K (p2, M1); cost(fourier_per) uses the fourier timing;
  no global base reached while phi did -> cell excluded (conservative against phi_hat; declared, M2);
  r = cost(rival) / cost(phi_hat); sign +1 if r > 1, -1 if r < 1, 0 (tie, excluded from n) if r == 1.
HC-train uses forward+backward, HC-inf uses forward; Holm over the two (alpha 0.025 then 0.05).
Testable only if n >= N_MIN = 7 (n <= 6: the first Holm step is unreachable even at 6/6).
Equivalence: median r and its 95 % sign-method CI inside [0.8, 1.25].
eps switch (declared): eps_H = 1e-5; if >= 6 of the 12 class-C targets have no global base reaching 1e-5,
eps_H = 1e-3, Holm applies at 1e-3 and 1e-5 is printed descriptively (p2, m3).
HC-B (secondary, outside Holm): rival = bspl3_s at the cubic B-spline node; printed with r and sign.
Also printed: every base separately, t(K) curves and the crossover K* (smallest K on the curve grid where
phi_hat is cheaper than the base, 1 thread float64, d_in = 1) and P_eps/K* per cell (p2, M6).
"""
import argparse, json, math, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
sys.path.insert(0, HERE)

GLOBAL = ("cheb", "fourier", "fourier_per", "rbf")
TIMING_OF = {"cheb": ("cheb_loop", "cheb_vec"), "fourier": ("fourier",), "fourier_per": ("fourier",),
             "rbf": ("rbf",), "bspl3": ("bspl3_s",), "phi_hat": ("phi_hat",)}
BAND = (0.8, 1.25)
N_MIN = 7


def binom_two_sided(s, n):
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(max(s, n - s), n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def threshold(n, alpha):
    """Smallest number of concordant signs s with two-sided p < alpha; None if unreachable."""
    for s in range((n + 1) // 2, n + 1):
        if binom_two_sided(s, n) < alpha:
            return s
    return None


def sign_ci(rs, level=0.95):
    rs = sorted(rs)
    n = len(rs)
    if n == 0:
        return None
    a = (1 - level) / 2
    k = 0
    while k + 1 <= n and sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n <= a:
        k += 1
    if k == 0:
        return [rs[0], rs[-1]]
    return [rs[k - 1], rs[n - k]]


def median(v):
    v = sorted(v)
    n = len(v)
    return None if n == 0 else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))


def load_times(path, threads=1, prec="f64"):
    """{(method, family, K, d_in): (fwd_med, fb_med)} over valid records of the main mode."""
    t = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("threads") != threads or r.get("prec") != prec or not r.get("valid"):
            continue
        t[(r["method"], r.get("family"), r["K"], r["d_in"])] = (r["fwd_med"], r["fb_med"])
    return t


def load_times_p3(path, threads=1, prec="f64", stat="min"):
    """p3: ({(target, eps): {(method, family, K, d_in): (fwd, fb)}}, curve times {same key: (fwd, fb)}).

    Only valid final attempts of protocol-p3/p4 records of the mode; statistic = per-layer minimum (L2);
    stat = "cpu_min" (process_time minimum) or "med" (wall median) for the p4 M1 sensitivity check.
    """
    cell, curve = {}, {}
    for line in open(path):
        r = json.loads(line)
        if (r.get("protocol") not in ("p3", "p4") or r.get("threads") != threads or r.get("prec") != prec
                or not r.get("valid") or not r.get("final")):
            continue
        key = (r["method"], r.get("family"), r["K"], r["d_in"])
        val = (r[f"fwd_{stat}"], r[f"fb_{stat}"])
        if r["kind"] == "cell":
            cell.setdefault((r["target"], r["eps"]), {})[key] = val
        else:
            curve[key] = val
    return cell, curve


def cost(times, base, K, d, family=None, which=1):
    vals = [times.get((m, family if m.startswith("phi_hat") else None, K, d))
            for m in TIMING_OF[base]]
    vals = [v[which] for v in vals if v is not None]
    return min(vals) if vals else None


def analyse(times, cells, fam_of, eps, which, block_times=None):
    """Cells of class C at eps -> list of dicts with r and sign (which: 0 fwd, 1 fwd+bwd).

    block_times (p3, L1): {(target, eps): times of that cell's block}; if given, every cost of a cell is
    read from its own block only (no block -> timing missing -> excluded, p2 M2).
    """
    from plan12c import k_per_edge
    rows = []
    targets = sorted({t for (t, m, e) in cells if t.startswith("c_") and e == eps})
    for t in targets:
        cp = cells.get((t, "phi_hat", eps))
        row = {"target": t, "eps": eps}
        if block_times is not None:
            times = block_times.get((t, eps), {})
        if cp is None or cp["node"] is None:
            row["note"] = "phi_hat did not reach eps (excluded, no sign)"; rows.append(row); continue
        Kp = k_per_edge("phi_hat", cp["node"], cp["dim"])
        c_phi = cost(times, "phi_hat", Kp, cp["dim"], fam_of.get((t, cp["node"]), "T"), which)
        rivals = {}
        for b in GLOBAL:
            cb = cells.get((t, b, eps))
            if cb is None or cb["node"] is None:
                continue
            Kb = k_per_edge(b, cb["node"], cb["dim"])
            cc = cost(times, b, Kb, cb["dim"], None, which)
            if cc is not None:
                rivals[b] = (cc, Kb, cb["node"])
        row.update({"phi_node": cp["node"], "phi_K": Kp, "phi_cost": c_phi, "per_base": {
            b: {"cost": v[0], "K": v[1], "P": v[2], "r": (v[0] / c_phi if c_phi else None)}
            for b, v in rivals.items()}})
        if not rivals:
            row["note"] = "no global base reached eps (excluded, conservative)"; rows.append(row); continue
        if c_phi is None:
            row["note"] = "phi_hat timing missing (excluded)"; rows.append(row); continue
        b, (cc, Kb, Pb) = min(rivals.items(), key=lambda kv: kv[1][0])
        r = cc / c_phi
        row.update({"rival": b, "r": r, "sign": (r > 1) - (r < 1)})
        cb3 = cells.get((t, "bspl3", eps))
        if cb3 is not None and cb3["node"] is not None:
            K3 = k_per_edge("bspl3", cb3["node"], cb3["dim"])
            c3 = cost(times, "bspl3", K3, cb3["dim"], None, which)
            if c3 is not None:
                row["HC_B"] = {"r": c3 / c_phi, "sign": (c3 > c_phi) - (c3 < c_phi), "K": K3}
        rows.append(row)
    return rows


def verdict(rows, alpha):
    used = [x for x in rows if x.get("sign") in (-1, 1)]
    n = len(used)
    plus = sum(1 for x in used if x["sign"] == 1)
    rs = [x["r"] for x in rows if x.get("r") is not None]
    med, ci = median(rs), sign_ci(rs)
    out = {"n": n, "plus": plus, "minus": n - plus, "median_r": med, "ci95": ci,
           "p": binom_two_sided(max(plus, n - plus), n) if n else None, "alpha": alpha,
           "threshold": threshold(n, alpha) if n >= N_MIN else None}
    if n < N_MIN:
        out["outcome"] = "not testable (n < 7)"
    elif out["p"] < alpha:
        out["outcome"] = "win" if plus > n - plus else "loss"
    elif ci and BAND[0] <= ci[0] and ci[1] <= BAND[1]:
        out["outcome"] = "equivalence"
    else:
        out["outcome"] = "difference not established"
    return out


def crossover(times, base, d=1):
    """Smallest K on the timed curve where phi_hat (family T) is cheaper than base (fwd+bwd)."""
    Ks = sorted({k for (m, f, k, dd) in times if m == "phi_hat" and f == "T" and dd == d})
    for K in Ks:
        a = times.get(("phi_hat", "T", K, d))
        b = cost(times, base, K, d, None, 1)
        if a and b and a[1] < b:
            return K
    return None


NOISE_SHARE_MAX = 0.20          # p3 L3 / p4 M3: > 20 % noisy class-C cell blocks -> HC not tested (load)
STATS = ("min", "cpu_min", "med")  # p4 M1: primary statistic first, then the declared sensitivity checks


def hc_verdicts(times, cells, fam_of, eps_H, block_times):
    """HC-train (fwd+bwd) and HC-inf (fwd), Holm on 2 (p2): {name: {"rows", "verdict"}}."""
    hyp = {}
    for name, which in (("HC-train", 1), ("HC-inf", 0)):
        hyp[name] = {"rows": analyse(times, cells, fam_of, eps_H, which, block_times)}
    vs = {k: verdict(v["rows"], 0.05) for k, v in hyp.items()}
    order = sorted(vs, key=lambda k: vs[k]["p"] if vs[k]["p"] is not None else 1.0)
    for i, k in enumerate(order):                     # Holm on 2; untestable counts with p = 1
        hyp[k]["verdict"] = verdict(hyp[k]["rows"], 0.05 / (2 - i))
    return hyp


def noise_share(path, plan_blocks, eps=None, threads=1, prec="f64"):
    """p4 M3: share of class-C cell blocks (at eps = eps_H if given) of the main mode whose last final
    attempt is noisy.

    The status of a block is the last final record of its (target, eps) in file order (a rerun of a block,
    p4 M3 decision (a), supersedes the first pass). Denominator: class-C cell blocks of the plan.
    """
    planned = [(b["target"], b["eps"]) for b in plan_blocks
               if b["kind"] == "cell" and (b["target"] or "").startswith("c_") and (eps is None or b["eps"] == eps)]
    status = {}
    for line in open(path):
        r = json.loads(line)
        if (r.get("protocol") not in ("p3", "p4") or r.get("threads") != threads or r.get("prec") != prec
                or r.get("kind") != "cell" or not r.get("final")):
            continue
        status[(r["target"], r["eps"])] = bool(r.get("noisy"))
    noisy = [k for k in planned if status.get(k) is True]
    missing = [k for k in planned if k not in status]
    share = len(noisy) / len(planned) if planned else 0.0
    return {"eps": eps, "classC_cell_blocks": len(planned), "noisy": len(noisy), "missing": len(missing),
            "share": share, "threshold": NOISE_SHARE_MAX, "triggered": share > NOISE_SHARE_MAX,
            "noisy_blocks": [list(k) for k in noisy], "missing_blocks": [list(k) for k in missing]}


def apply_noise_rule(hyp, ns):
    """p4 M3: if the rule triggers, HC-train/HC-inf are 'not tested due to load'; the computed verdict is
    kept as 'descriptive_outcome' (author's decision (b)); nothing else changes."""
    if not ns["triggered"]:
        return hyp
    for k in hyp:
        v = hyp[k]["verdict"]
        v["descriptive_outcome"] = v["outcome"]
        v["outcome"] = "not tested due to load"
    return hyp


def crossover_report(times, plan_blocks, d=1):
    """p4 m6: K* per base on the valid curve blocks, plus the curve K dropped as noisy/missing; if a dropped
    K lies below K*, K* is only an upper bound (the crossover may lie at any dropped K below it)."""
    planned = sorted({b["K"] for b in plan_blocks if b["kind"] == "curve" and b["d_in"] == d})
    timed = {k for (m, f, k, dd) in times if m == "phi_hat" and f == "T" and dd == d}
    dropped = [K for K in planned if K not in timed]
    out = {}
    for b in GLOBAL:
        if b == "fourier_per":
            continue
        ks = crossover(times, b, d)
        below = [K for K in dropped if ks is not None and K < ks]
        out[b] = {"K_star": ks, "dropped_K_below": below,
                  "K_star_is_upper_bound": bool(below)}
    return {"d_in": d, "dropped_K": dropped, "bases": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    a = ap.parse_args()
    import plan12c as PL
    import compute12c as CC
    tpath = os.path.join(HERE, "raw", "time12c-stub.jsonl" if a.stub else "time12c.jsonl")
    plan_blocks = PL.plan_p3(a.stub)
    cells = {(c["target"], c["method"], c["eps"]): c for c in PL.cells(a.stub)}
    fam_of = {k: CC.modal_family(v)[0] for k, v in PL.families(a.stub).items()}
    nC = len({t for (t, m, e) in cells if t.startswith("c_")})
    no_glob = sum(1 for t in {t for (t, m, e) in cells if t.startswith("c_")}
                  if not any(cells.get((t, b, 1e-5), {}).get("node") for b in GLOBAL))
    eps_H = 1e-3 if no_glob >= 6 else 1e-5
    ns = noise_share(tpath, plan_blocks, eps=eps_H)
    res = {"protocol": "p4", "statistic": "min", "eps_H": eps_H, "n_classC": nC, "no_global_at_1e-5": no_glob,
           "noise": ns, "hypotheses": {}, "sensitivity": {}}
    for stat in STATS:                                # p4 M1: same rule on min wall, min CPU, median wall
        block_times, times = load_times_p3(tpath, stat=stat)
        hyp = apply_noise_rule(hc_verdicts(times, cells, fam_of, eps_H, block_times), ns)
        if stat == "min":
            res["hypotheses"] = hyp
            other = 1e-5 if eps_H == 1e-3 else 1e-3
            res["descriptive_other_eps"] = {k: verdict(analyse(times, cells, fam_of, other, w, block_times),
                                                       0.05) for k, w in (("train", 1), ("inf", 0))}
            res["crossover"] = crossover_report(times, plan_blocks)
            ks = {b: v["K_star"] for b, v in res["crossover"]["bases"].items()}
            res["P_over_Kstar"] = {r["target"]: {b: (r["phi_K"] / ks[b] if ks.get(b) else None) for b in ks}
                                   for r in hyp["HC-train"]["rows"] if r.get("phi_K")}
        else:
            res["sensitivity"][stat] = {k: {x: hyp[k]["verdict"].get(x) for x in
                                            ("outcome", "n", "plus", "median_r", "ci95", "p")} for k in hyp}
    res["sensitivity_differs"] = {k: sorted(s for s in res["sensitivity"]
                                            if res["sensitivity"][s][k]["outcome"]
                                            != res["hypotheses"][k]["verdict"]["outcome"])
                                  for k in res["hypotheses"]}
    res["thresholds"] = {n: {"single": threshold(n, 0.05), "holm1": threshold(n, 0.025)}
                         for n in range(7, 13)}
    out = os.path.join(HERE, "raw", "analyse12c-stub.json" if a.stub else "analyse12c.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(f"noise: {ns['noisy']}/{ns['classC_cell_blocks']} class-C cell blocks noisy "
          f"(share {ns['share']:.2f}, rule > {NOISE_SHARE_MAX:.2f} triggered={ns['triggered']}); "
          f"missing {ns['missing']}")
    for k in res["hypotheses"]:
        print(k, res["hypotheses"][k]["verdict"])
        print(k, "sensitivity:", {s: res["sensitivity"][s][k]["outcome"] for s in res["sensitivity"]},
              "differs:", res["sensitivity_differs"][k])
    c = res["crossover"]
    print("crossover K*:", {b: v["K_star"] for b, v in c["bases"].items()}, "dropped curve K (d=1):",
          c["dropped_K"], "K* upper bound only:", [b for b, v in c["bases"].items() if v["K_star_is_upper_bound"]])


if __name__ == "__main__":
    main()
