"""ES1: -eps u'' + u' = f on [0,1], u(0)=u(1)=0 (plans/experiment-plan-ES1.md).

python run_es1.py [--eps 1e-1,1e-2] [--part a] | --smoke
"""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import argparse, itertools, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es_common as C  # noqa: E402

GENS = ["B", "TE", "EP", "CB3", "CHEB"]
GRIDS = ["uniform", "shishkin_right", "geometric"]
EPS, NS, FS = [1e-1, 1e-2, 1e-3, 1e-4], [8, 16, 32, 64], ["f1", "f2"]
SCHEMES = ["quarter", "mid", "node04"]


def cell(fid, eps, N, gname, scheme, gen):
    u, du, f = C.es1_exact(fid, eps)
    tl = max(0.0, 1 - 3 * eps * math.log(1 / eps))
    T = C.test_grid(0.0, 1.0, [(tl, 1.0)])
    masks = {"E_layer": T >= tl, "E_out": T < tl}
    rec = dict(exp="ES1", f=fid, eps=eps, N=N, grid=gname, scheme=scheme,
               gen=gen, eN=eps * N, t_layer=tl)
    try:
        x = C.grid(gname, N, eps)
        bas = C.basis(gen, x, {"lam": 1 / eps})
        cp = C.colloc(x, scheme)
        rec.update(C.run_cell(bas, lambda t: (0.0, 1.0, -eps), lambda t: f(C.np_(t)),
                              [(0.0, 0, 0.0), (1.0, 0, 0.0)], cp, u, du, None, T, masks))
        rec["status"] = "ok"
    except Exception as ex:  # recorded, never silently dropped
        rec.update(status="error", error=f"{type(ex).__name__}: {ex}")
    return rec


def combos(eps_list):
    for fid, eps, N, g, s, gen in itertools.product(FS, eps_list, NS, GRIDS, SCHEMES, GENS):
        adm = C.ADMISSIBLE[s]
        if adm is None or gen in adm:
            yield fid, eps, N, g, s, gen


def show(r):
    keys = ["E", "E_layer", "E_out", "E_d1", "E0", "E0_layer", "cond", "t_sec"]
    v = " ".join(f"{k}={r[k]:.2e}" for k in keys if r.get(k) is not None)
    print(f"{r['f']} eps={r['eps']:g} N={r['N']} {r['grid']} {r['scheme']} "
          f"{r['gen']}: {r['status']} {v} {r.get('error', '')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", default=",".join(map(str, EPS)))
    ap.add_argument("--part", default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.smoke:
        print("sympy:", C.sympy_checks())
        todo = [(fid, 1e-2, 16, "uniform", "quarter", g) for fid in FS for g in ("B", "TE")]
        todo += [("f2", 1e-4, 8, "uniform", "quarter", g) for g in ("TE", "EP")]  # corner probe
    else:
        todo = list(combos([float(e) for e in a.eps.split(",")]))
    recs = []
    for c in todo:
        recs.append(cell(*c))
        if a.smoke:
            show(recs[-1])
    dt = time.perf_counter() - t0
    bad = sum(r["status"] != "ok" for r in recs)
    print(f"ES1 cells={len(recs)} errors={bad} wall={dt:.1f}s "
          f"per_cell={dt / max(1, len(recs)):.3f}s full_cells={len(list(combos(EPS)))}")
    if not a.smoke:
        out = _P.RAW / f"ES1-bl{'-' + a.part if a.part else ''}.json"
        C.dump(out, C.stamp(__file__, {"eps": a.eps, "N": NS, "grids": GRIDS, "gens": GENS,
                                       "schemes": SCHEMES, "w_bc": 10, "geometric_q": 0.9,
                                       "shishkin_C": 3.0, "wall_s": dt}), recs)
        print("wrote", out)


if __name__ == "__main__":
    main()
