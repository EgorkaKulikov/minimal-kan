# -*- coding: utf-8 -*-
"""EX2 = EC5 (plan -EX-p3/-p4/-p9; A-41, A-44, A-45). --lsq: E_lsq(12), interpretability, N_tol (EC1-all, EX1-all);
--train --seeds A-B: run_ec2.train, checkpoints (pairwise tau_t in summarize_ex, A-45 B1), interpretability:
e_theta^fit (continuous, primary), direct reading (spec only), STLSQ (secondary). MLP 13 parameters."""
import argparse, json, math, sys, time
from pathlib import Path
import torch
S0 = Path(__file__).resolve().parent
sys.path.insert(0, str(S0))
import ex2_common as X2                                   # noqa: E402
import ex2_interp as XI                                   # noqa: E402
import ex2_io as IO                                       # noqa: E402
from run_ec2 import train                                 # noqa: E402
NOTE = "STLSQ-oracle: secondary row, does not discriminate parametrizations (A-44 (a))"


def interp(S, yf, yv, v, seed):
    it = X2.interp(S, yf, yv)
    return dict(XI.formula(S, yf), **XI.direct(S, v, yf, seed), stlsq=dict(cls_ok=it["cls_ok"], cls_ok_rel=XI.relax(S, it), e_theta=it["e_theta"],
                                              n_terms=it["n_terms"]))


def s_at(cp, tau):
    c = next((c for c in cp if c[2] <= tau), None)
    return None if c is None else ([c[1], 0] if c[0] == "adam" else [X2.C.T5.ADAM_STEPS, c[1]])


def lsq_part(S, vs, doc):
    have = {(r["variant"], r["data_seed"]) for r in doc.setdefault("lsq", [])}
    for v in [v for v in vs if v in S["lsq"]]:
        for s in (sorted(S["thn"]) if v == "spec_hat_n" else [None]):
            if (v, s) not in have:
                r = S["lsq"][v][s] if s else S["lsq"][v]
                doc["lsq"].append(dict(variant=v, data_seed=s, E_lsq=r["E"], **interp(S, r["yf"], r["yv"], v, s or 1)))
                print("LSQ", json.dumps(doc["lsq"][-1], default=float), flush=True)


def train_part(S, vs, seeds, doc, out):
    have = {(r["variant"], r["seed"]) for r in doc["records"]}
    for v in vs:
        for s in [s for s in seeds if (v, s) not in have]:
            t0, r = time.time(), dict(variant=v, seed=s, data_seed=X2.DSEED(s) if v == "spec_hat_n" else None)
            try:
                net = X2.build(S, v, s)
                r["n_params"] = sum(p.numel() for p in net.parameters() if p.requires_grad)
                cp, st, tt, status = train(net, S)
                with torch.no_grad():
                    ev = lambda t: net(torch.as_tensor(t, dtype=X2.C.DT)[:, None]).reshape(-1).numpy()  # noqa: E731
                    yf, yv = ev(S["tf"]), ev(S["tv"])
                r.update(E=cp[-1][2] if cp else math.nan, status=status, reached=st is not None, s_adam=st and st[0],
                         k_lbfgs=st and st[1], s_pre=s_at(cp, S["tau_pre"]), t_train=tt, checkpoints=cp,
                         **interp(S, yf, yv, v, s))
            except Exception as e:                        # noqa: BLE001
                r.update(status="error", error=repr(e)[:200], E=math.nan, reached=False)
            r["t_wall"] = time.time() - t0
            doc["records"].append(r)
            out.write_text(json.dumps(doc, indent=1, default=float))
            print("TRAIN", json.dumps({k: x for k, x in r.items() if k != "checkpoints"}, default=float), flush=True)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--part", "--target", "--seeds", "--out"):
        ap.add_argument(k, default={"--target": X2.TS, "--seeds": "1-10"}.get(k))
    ap.add_argument("--lsq", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--vars", nargs="+")
    ap.add_argument("--dseeds", type=int, nargs="+", default=list(X2.D.SEEDS))
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    out = Path(a.out) if a.out else IO.RAW / f"EX2-{a.part}.json"
    S = X2.setup(a.target, tuple(a.dseeds))
    doc = json.loads(out.read_text()) if out.exists() else dict(exp="EX2", part=a.part, target=a.target, records=[])
    doc.update(e_fit_exact=XI.formula(S, S["T"]["f"](S["tf"]))["e_theta_fit"], tau_t=S["tau"], tau_src=S["tau_src"], tau_pre=S["tau_pre"], c12=S["c12"], stlsq_note=NOTE,
               theta_n={k: v.tolist() for k, v in S["thn"].items()}, replicate_kind="seeds" if a.train else "data seeds",
               deviations=dict(mlp="13 parameters, nearest to 12 (mlp_width_for_budget; A-44 (c))"))
    if a.lsq:
        assert a.target != X2.TS or (IO.RAW / "EX1-all.json").exists(), "run rerun_ex.sh ex1 before EX2_lsq"
        lsq_part(S, a.vars or X2.LSQV, doc)
        doc["N_tol"] = IO.ntol(a.target)
    if a.train:
        train_part(S, a.vars or X2.VARS, seeds, doc, out)
    doc["stamp"] = IO.stamp(" ".join(["run_ex2.py"] + sys.argv[1:]), a.seeds if a.train else ",".join(map(str, a.dseeds)))
    out.write_text(json.dumps(doc, indent=1, default=float))
    print("WROTE", out, "tau_t=%.2e tau_pre=%.2e c12=%s" % (S["tau"], S["tau_pre"], S["c12"]), flush=True)


if __name__ == "__main__":
    main()
