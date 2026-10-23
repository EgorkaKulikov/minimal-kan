"""ES4: shape-parameter regimes (plans/experiment-plan-ES4.md).

python run_es4.py --prob f2|f1|ET [--eps 1e-2,1e-3] [--grid uniform,shishkin_right] | --smoke
"""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es24_common as E                                # noqa: E402
import es4_lib as L                                    # noqa: E402
from es24_common import C                              # noqa: E402

K, SIGS, MUS = 200, [0., .01], [1., 100.]
DELTAS = [-.15, -.05, -.01, 0., .01, .05, .15]


def run_config(pid, eps, gname, sigs, seeds, mus, deltas):
    P = L.prob(pid, eps, gname)
    t0 = time.perf_counter()
    m1 = L.mode1(P, deltas)
    out = dict(exp="ES4", prob=pid, eps=eps, grid=gname, th_true=P["th"].tolist(), mode1=m1,
               slopes=L.slopes(m1), mode2=[], mode3=[])
    if pid != "f1":
        th, J, nev = E.search(lambda th: L.vp(P, th, None, 0.)[0], P["fam"])
        out["neg_control"] = L.est(P, th, J=J, J_true=L.vp(P, P["th"], None, 0.)[0],
                                   **E.ST.quality(lambda t: L.vp(P, t, None, 0.)[0], J, P["th"]),
                                   n_eval=nev, **L.solve(P, th))
        su = float(abs(P["u"](P["T"])).max())
        for sg in sigs:
            for sd in seeds:
                parts = E.data(P["u"], P["a"], P["b"], K, sg, sd, su)
                Lv = E.val_loss(P["mk_est"], *parts[:2])
                th, v, nev = E.search(Lv, P["fam"])
                out["mode2"].append(L.est(P, th, sigma=sg, seed=sd, val_err=v,
                                          **E.ST.quality(Lv, v, P["th"]), **L.solve(P, th)))
                for mu in mus:
                    Jm = lambda t: L.vp(P, t, parts[0], mu)[0]
                    th, J, nev = E.search(Jm, P["fam"])
                    q = E.ST.quality(Jm, J, P["th"])
                    J, c, B = L.vp(P, th, parts[0], mu)
                    rc = L.solve(P, th)
                    out["mode3"].append(L.est(P, th, mu=mu, sigma=sg, seed=sd, J=J, **q, **{
                        "joint_" + k: v for k, v in L.errs(P, B, c).items()},
                        colloc_E=rc["E"], colloc_E_layer=rc.get("E_layer")))
    out["t_sec"] = time.perf_counter() - t0
    return out


def show(o):
    f = lambda d: " ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in d.items() if k != "mode")
    print(f"ES4 {o['prob']} eps={o['eps']} {o['grid']} th*={o['th_true']} t={o['t_sec']:.1f}s")
    for r in o["mode1"]:
        print("  m1", f(r))
    print("  slopes", o["slopes"])
    if "neg_control" in o:
        print("  neg", f(o["neg_control"]))
    for r in o["mode2"] + o["mode3"]:
        print("  m2" if "val_err" in r else "  m3", f(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", default="f2")
    ap.add_argument("--eps", default="1e-2,1e-3")
    ap.add_argument("--grid", default="uniform,shishkin_right")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        show(run_config("f2", 1e-2, "uniform", [.01], [1], MUS, [-.05, -.01, 0., .01, .05]))
        return show(run_config("f1", 1e-2, "uniform", [], [], [], [-.05, -.01, 0., .01, .05]))
    cfg = ([(None, "uniform")] if a.prob == "ET" else
           [(float(e), g) for e in a.eps.split(",") for g in a.grid.split(",")])
    t0 = time.perf_counter()
    recs = [run_config(a.prob, e, g, SIGS, E.SEEDS, MUS, DELTAS) for e, g in cfg]
    dt = time.perf_counter() - t0
    st = C.stamp(__file__, dict(prob=a.prob, cfg=cfg, N_TE=L.N_TE, N_ET=L.N_ET, N_est=L.N_EST,
                                K=K, sigma=SIGS, mu=MUS, deltas=DELTAS, scheme="quarter",
                                w_bc=L.W_BC, ref=E.REF, search=E.ST.CFG, wall_s=dt))
    st.update(stochastic=True, seeds=E.SEEDS)
    for m in (E, L, E.ST):
        st["sha256"][Path(m.__file__).name] = E.sha(m.__file__)
    out = _P.RAW / f"ES4-{a.prob}.json"
    C.dump(out, st, recs)
    print(f"ES4 {a.prob} configs={len(recs)} wall={dt:.1f}s wrote {out}")


if __name__ == "__main__":
    main()
