"""Markdown tables from raw/ES1-bl-{a,b}.json, raw/ES3-odes*.json -> tables/ (A-4 outcomes)."""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import glob, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parents[1]
MACH = 1e-13


def load(pats):
    out = []
    for pat in pats:   # r3: explicit names must exist (no silent glob)
        assert any(ch in pat for ch in "*?[") or (_P.RAW / pat).exists(), pat
    for p in [q for pat in pats for q in sorted(glob.glob(str(_P.RAW / pat)))]:
        out += json.loads(Path(p).read_text())["records"]
    return [r for r in out if r["status"] == "ok"], [r for r in out if r["status"] != "ok"]


def fmt(v):
    return "—" if v is None or not math.isfinite(v) else f"{v:.1e}"


def outcome(e_ref, e):
    if e_ref is None or e is None:
        return "n/a"
    if min(e_ref, e) < MACH:
        return "машинный уровень"
    r = e_ref / e
    return f"WIN {r:.1f}" if r >= 2 else (f"LOSS {r:.2f}" if r <= .5 else f"PARITY {r:.2f}")


def table(rows, cols, get, title):
    s = [f"\n**{title}**\n", "| | " + " | ".join(map(str, cols)) + " |",
         "|" + "---|" * (len(cols) + 1)]
    s += ["| " + str(rw) + " | " + " | ".join(get(rw, c) for c in cols) + " |" for rw in rows]
    return s


def es1(recs, errs):
    idx = {(r["f"], r["scheme"], r["grid"], r["eps"], r["N"], r["gen"]): r for r in recs}
    eN = sorted({(r["eps"], r["N"]) for r in recs}, key=lambda p: (-p[0], p[1]))
    gens, grids = ["B", "TE", "EP", "CB3", "CHEB"], ["uniform", "shishkin_right", "geometric"]
    for m in ["E_layer", "E", "E_out", "E_d1", "E0_layer", "cond"]:
        L = [f"# ES1: {m}"]
        for f, s, g in [(f, s, g) for f in ("f1", "f2") for s in ("quarter", "mid", "node04")
                        for g in grids]:
            gt = lambda rw, c: fmt(idx.get((f, s, g) + rw + (c,), {}).get(m))
            L += table(eN, gens, gt, f"{f}, {s}, {g}; rows (eps, N)"
                       + ("; CB3 справочно (план §2)" if g != "uniform" else ""))
        (_P.TABLES / f"ES1-{m}.md").write_text("\n".join(L) + "\n")
    L = ["# H-ES1: TE vs B by E_layer (A-4), f2, eps*N <= 1"]
    ok = True
    for s in ("quarter", "node04"):
        def gt(rw, g):
            nonlocal ok
            b, t = (idx.get(("f2", s, g) + rw + (k,), {}).get("E_layer") for k in ("B", "TE"))
            o = outcome(b, t)
            ok = ok and o.startswith("WIN")
            return o
        L += table([p for p in eN if p[0] * p[1] <= 1], grids, gt, f"scheme {s}")
    L.append(f"\nH-ES1 verdict: {'not refuted' if ok else 'REFUTED'}")
    L += ["\n# f1 identity check (TE, rule 20): max E over cells = " + fmt(max(
        [r["E"] for r in recs if r["f"] == "f1" and r["gen"] == "TE"], default=float("nan")))]
    L += ["\n# Two-factor decomposition of log10 E_layer (B,TE,EP x grids), f2",
          "| scheme | eps | N | SS_gen | SS_grid | SS_res | leading |", "|---|---|---|---|---|---|---|"]
    for s in ("quarter", "node04"):
        for e, N in eN:
            Y = np.array([[math.log10(max(idx.get(("f2", s, g, e, N, k), {}).get("E_layer", np.nan),
                                          1e-16)) for g in grids] for k in ("B", "TE", "EP")])
            if not np.isfinite(Y).all():   # r3: excluded triples are listed
                L.append(f"| {s} | {e:g} | {N} | — | — | — | excluded |")
                continue
            mu, rg, cg = Y.mean(), Y.mean(1), Y.mean(0)
            sg, sr = 3 * ((rg - mu) ** 2).sum(), 3 * ((cg - mu) ** 2).sum()
            se = ((Y - rg[:, None] - cg[None, :] + mu) ** 2).sum()
            L.append(f"| {s} | {e:g} | {N} | {sg:.2f} | {sr:.2f} | {se:.2f} | "
                     f"{'gen' if sg > sr else 'grid'} |")
    L += ["\n# errors", *[f"- {r['f']} {r['eps']} {r['N']} {r['grid']} {r['scheme']} "
                          f"{r['gen']}: {r['error']}" for r in errs]]
    (_P.TABLES / "ES1-hypothesis.md").write_text("\n".join(L) + "\n")


def es3(recs, errs):
    by = defaultdict(dict)
    for r in recs:
        by[(r["problem"], r["eps"], r["grid"])][(r["N"], r["gen"])] = r
    L = ["# ES3"]
    for key in sorted(by, key=str):
        d = by[key]
        Ns = sorted({k[0] for k in d})
        gens = list(dict.fromkeys(k[1] for k in d))
        for m in ["E", "E_d1", "E_d2", "E0", "cond"]:
            L += table(Ns, gens, lambda N, g: fmt(d.get((N, g), {}).get(m)), f"{key}: {m}")
    d = by.get(("d", None, "uniform"), {})
    pairs = [("B", "T3"), ("B", "T1"), ("T1", "T3")]
    L += table(sorted({k[0] for k in d}), [f"{p}->{q}" for p, q in pairs],
               lambda N, c: outcome(*(d.get((N, g), {}).get("E") for g in c.split("->"))),
               "H-ES3 (d): outcome E_ref -> E (A-4)")
    L += ["\n# errors", *[f"- {r['problem']} {r['eps']} {r['N']} {r['gen']}: {r['error']}"
                          for r in errs]]
    (_P.TABLES / "ES3-odes.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    (_P.TABLES).mkdir(exist_ok=True)
    for pat, fn in ((("ES1-bl-a.json", "ES1-bl-b.json"), es1), (("ES3-odes.json",), es3)):
        ok, bad = load(pat)
        if ok or bad:
            fn(ok, bad)
            print(pat, "ok:", len(ok), "errors:", len(bad))
