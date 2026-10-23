"""ES2/ES4 integrity: record counts vs plans, NaN/Inf scan, error status, A-20 flags.

python check_es24_integrity.py FILE... > raw/ES24-integrity-A22.txt
ES2 parts t{i}a (K=50,200) and t{i}b (K=1000) are summed per (fam, theta) before
the count check (A-22 rerun split); NaN/Inf and status are checked per file.
"""
import json, math, re, sys
from collections import Counter
from pathlib import Path

ES4_EXP = {  # prob: (configs, mode1 per config, mode2, mode3)
    "f1": (4, 7, 0, 0), "f2": (4, 7, 10, 20), "ET": (1, 13, 10, 20)}
ES2_PER_TH = {"ET": 60, "EP": 60, "TE": 60}   # |K|*|sigma|*|seeds| = 3*4*5
ES2_K = [50, 200, 1000]


def bad_floats(o, path=""):
    if isinstance(o, float):
        return [path] if (math.isnan(o) or math.isinf(o)) else []
    if isinstance(o, dict):
        return [p for k, v in o.items() for p in bad_floats(v, f"{path}.{k}")]
    if isinstance(o, list):
        return [p for i, v in enumerate(o) for p in bad_floats(v, f"{path}[{i}]")]
    return []


def check_es4(d, name):
    prob = d["records"][0]["prob"]
    nc, n1, n2, n3 = ES4_EXP[prob]
    R, ok = d["records"], True
    print(f"{name}: configs={len(R)} expected={nc} {'OK' if len(R) == nc else 'MISMATCH'}")
    ok &= len(R) == nc
    for r in R:
        got = (len(r["mode1"]), len(r["mode2"]), len(r["mode3"]))
        good = got == (n1, n2, n3) and ((prob == "f1") or "neg_control" in r)
        ok &= good
        print(f"  eps={r['eps']} {r['grid']}: mode1/2/3={got} expected={(n1, n2, n3)}"
              f" neg={'neg_control' in r} t={r['t_sec']:.1f}s {'OK' if good else 'MISMATCH'}")
    return ok


def check_es2(d, name):
    R, st = d["records"], d["stamp"]
    cfg = st["params"]
    ns = cfg.get("n", [4, 8, 16])
    nth = len(cfg.get("th", [None]))
    fam = R[0]["fam"]
    exp = ES2_PER_TH[fam] * nth * len(ns)
    ok = len(R) == exp
    print(f"{name}: records={len(R)} expected={exp} (n={ns}, th={nth}) {'OK' if ok else 'MISMATCH'}")
    cnt = Counter((tuple(r["th_true"]), r["n"]) for r in R)
    ok &= len(set(cnt.values())) == 1
    print(f"  per (th,n): {sorted(set(cnt.values()))} keys={len(cnt)}")
    keys = Counter((tuple(r["th_true"]), r["n"], r["K"], r["sigma"], r["seed"]) for r in R)
    dup, Ks = sum(v > 1 for v in keys.values()), sorted({r["K"] for r in R})
    ok &= dup == 0 and Ks == ES2_K
    print(f"  duplicate (th,n,K,sigma,seed)={dup} K={Ks} expected K={ES2_K}")
    ns_st = sum("stlsq" in r for r in R)
    exp_st = ES2_PER_TH[fam] * nth
    ok &= ns_st == exp_st
    print(f"  stlsq cells={ns_st} expected={exp_st} {'OK' if ns_st == exp_st else 'MISMATCH'}")
    flags = Counter((r["n"], r.get("exist_ok"), r.get("in_proven_region")) for r in R)
    print(f"  (n, exist_ok, in_proven_region): {sorted(flags.items(), key=str)}")
    miss = sum("in_proven_region" not in r for r in R)
    ok &= miss == 0
    print(f"  missing in_proven_region: {miss}")
    fails = sum(r["status"] == "ok" and r["dir"]["E_test"] >= 0.5 for r in R)
    print(f"  dir E_test>=0.5 (A-17 failures, not errors): {fails}")
    return ok


def main():
    allok, groups = True, {}
    for f in sys.argv[1:]:
        p, name = Path(f), Path(f).name
        if not p.exists():
            print(f"{name}: MISSING"); allok = False; continue
        d = json.loads(p.read_text())
        R = d["records"]
        if R and R[0]["exp"] == "ES4":
            allok &= check_es4(d, name)
        else:  # A-22: part t{i}a (K=50,200) + t{i}b (K=1000) = one (fam, theta) set
            key = re.sub(r"(t\d+)[ab]$", r"\1", p.stem)
            groups.setdefault(key, []).append((name, d))
            print(f"{name}: records={len(R)} -> joint check {key}")
        err = [r for r in R if r.get("status", "ok") != "ok"]
        bad = bad_floats(R)
        print(f"  status_errors={len(err)} nan_inf_count={len(bad)} first={bad[:5]}")
        if err:
            print(f"  first error: {err[0].get('error')}")
        allok &= not err and not bad
    for key, parts in sorted(groups.items()):
        d = {"records": [r for _, x in parts for r in x["records"]], "stamp": parts[0][1]["stamp"]}
        allok &= check_es2(d, "+".join(n for n, _ in parts))
    print(f"INTEGRITY {'PASS' if allok else 'FAIL'}")

if __name__ == "__main__":
    main()
