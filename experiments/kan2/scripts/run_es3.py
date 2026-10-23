"""ES3: set of linear ODEs with closed-form solutions (plans/experiment-plan-ES3.md).

python run_es3.py [--only a,b,c,d] [--part x] | --smoke
"""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import argparse, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es_common as C  # noqa: E402
from es_exact import problem, ZETA, W0, WD  # noqa: E402

NS, EPS = [8, 16, 32, 64], [1e-1, 1e-2, 1e-3, 1e-4]
SC = "quarter"


def cell(pid, eps, N, gname, gen):
    P = problem(pid, eps)
    T = C.test_grid(P["a"], P["b"], P["layers"])
    rec = dict(exp="ES3", problem=pid, eps=eps, N=N, grid=gname, scheme=SC, gen=gen)
    try:
        x = C.grid(gname, N, eps, P["a"], P["b"])
        hmax = float((x[1:] - x[:-1]).max())
        om = {"ET": WD, "T3": 3.0, "T1": 1.0}.get(gen)
        rec.update(max_h=hmax, omega_h=None if om is None else om * hmax,
                   exist_ok=None if om is None else bool(om * hmax < math.pi))
        bas = C.basis(gen, x, P["prm"])
        rec.update(C.run_cell(bas, P["co"], lambda t: P["f"](C.np_(t)), P["bc"],
                              C.colloc(x, SC), P["u"], P["du"], P["d2u"], T, {}))
        rec["status"] = "ok"
    except Exception as ex:
        rec.update(status="error", error=f"{type(ex).__name__}: {ex}")
    return rec


def combos(only):
    for pid in only:
        P = problem(pid, 0.1)
        for eps in (EPS if pid == "a" else [None]):
            for N in NS:
                for g in P["grids"]:
                    for gen in P["gens"]:
                        yield pid, eps, N, g, gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="a,b,c,d")
    ap.add_argument("--part", default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.smoke:
        todo = [("b", None, 16, "uniform", g) for g in ("ET", "B")]
        todo += [("a", 1e-4, 16, g, "H") for g in ("uniform", "shishkin_both")]  # probe
    else:
        todo = list(combos(a.only.split(",")))
    recs = [cell(*c) for c in todo]
    dt = time.perf_counter() - t0
    if a.smoke:
        for r in recs:
            v = " ".join(f"{k}={r[k]:.2e}" for k in ("E", "E_d1", "E_d2", "E0", "cond", "t_sec")
                         if r.get(k) is not None)
            print(f"ES3 {r['problem']} eps={r['eps']} N={r['N']} {r['grid']} {r['gen']}: "
                  f"{r['status']} omega_h={r.get('omega_h')} {v} {r.get('error', '')}")
    print(f"ES3 cells={len(recs)} errors={sum(r['status'] != 'ok' for r in recs)} "
          f"wall={dt:.1f}s full_cells={len(list(combos('abcd')))}")
    if not a.smoke:
        out = _P.RAW / f"ES3-odes{'-' + a.part if a.part else ''}.json"
        C.dump(out, C.stamp(__file__, {"only": a.only, "N": NS, "eps_a": EPS, "scheme": SC,
                                       "zeta": ZETA, "w0": W0, "w_bc": 10, "wall_s": dt}), recs)
        print("wrote", out)


if __name__ == "__main__":
    main()
