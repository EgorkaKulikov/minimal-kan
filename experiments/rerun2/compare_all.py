"""Compare rerun2 raw JSON with (a) d27e38e (rerun 1) and (b) *.c61f005.superseded.

Numeric leaves are split into timing leaves (path contains a timing token)
and the rest.  For the rest: count differing leaves, max relative difference
(|x-y|/max(|x|,|y|); both < 1e-13 -> treated as equal, rule 7) and its path.
usage: compare_all.py [file.json ...]   (default: the rerun2 set)
"""
import json, math, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")
FILES = ["E8-shape", "E810-fixups", "E13-direct", "E13-matched", "E15-stability",
         "E15-scale", "E16-structure", "E16-l2-seeds", "E5-multidim", "E5b-depth",
         "E14-timing"]
TIMING = re.compile(r"(sec|second|_ms|/ms|time|wall|/t/|/t_|warm|eta|speed|"
                    r"ratio_t|per_epoch|/raw\[|elapsed|threads|load)", re.I)


def leaves(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{p}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f"{p}[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield p, float(o)


def cmp(new, old):
    a, b = dict(leaves(new)), dict(leaves(old))
    res = {"only_new": len(set(a) - set(b)), "only_old": len(set(b) - set(a))}
    for kind in ("value", "timing"):
        keys = [k for k in sorted(set(a) & set(b))
                if bool(TIMING.search(k)) == (kind == "timing")]
        nd, mx, worst = 0, 0.0, None
        for k in keys:
            x, y = a[k], b[k]
            if x == y or (math.isnan(x) and math.isnan(y)):
                continue
            if abs(x) < 1e-13 and abs(y) < 1e-13:
                continue
            nd += 1
            r = abs(x - y) / max(abs(x), abs(y))
            if r > mx:
                mx, worst = r, (k, y, x)
        res[kind] = {"n": len(keys), "ndiff": nd, "max_rel": mx, "worst": worst}
    return res


def main():
    names = sys.argv[1:] or [f + ".json" for f in FILES]
    out = {}
    for nm in names:
        p = os.path.join(RAW, nm)
        if not os.path.exists(p):
            continue
        new = json.load(open(p))
        r = {}
        try:
            old = json.loads(subprocess.check_output(
                ["git", "show", f"d27e38e:experiments/raw/{nm}"], cwd=HERE))
            r["vs_rerun1_d27e38e"] = cmp(new, old)
        except Exception as e:
            r["vs_rerun1_d27e38e"] = str(e)
        s = p + ".c61f005.superseded"
        if os.path.exists(s):
            r["vs_c61f005"] = cmp(new, json.load(open(s)))
        out[nm] = r
        for ref, c in r.items():
            if isinstance(c, str):
                print(nm, ref, c); continue
            v, t = c["value"], c["timing"]
            print(f"{nm:20s} {ref:18s} value {v['ndiff']}/{v['n']} max_rel={v['max_rel']:.2e}"
                  f" | timing {t['ndiff']}/{t['n']} | only new/old {c['only_new']}/{c['only_old']}")
            if v["worst"]:
                print("    worst value:", v["worst"])
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "logs", "compare-rerun2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
