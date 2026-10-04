"""EC2 (plan experiment-plan-EC-p2.md v4): stability and steps to tolerance. Part = cfg x variant; seeds 3
([1,1]) | 10 ([2,R,1]); Adam 3000 + LBFGS 25 step calls (ES5); E_test checkpoints every 50 Adam steps and after
every LBFGS step; S_tol = first checkpoint with E<=tau (s_adam, k_lbfgs). Resume per seed by
raw/EC2-<cfg>_<var>.json. --timing: EC2-t (ec2_timing). --probe: output to raw/probe/ (not resumed)."""
import os
import sys
if "--timing" in sys.argv:          # EC2-t: 1 thread, set before torch is loaded
    os.environ.update({k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                        "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS")})
import argparse, json, math, time  # noqa: E402
from pathlib import Path           # noqa: E402
import torch                        # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ec2_common as C              # noqa: E402
import ec2_nets as N                # noqa: E402
T5, EVERY = C.T5, 50


def train(net, S):
    X, y, cp, s, tt = S["Xtr"], S["ytr"], [], None, 0.0
    loss = lambda: torch.mean((net(X).reshape(-1) - y) ** 2)  # noqa: E731

    def check(stage, k):
        nonlocal s
        e = C.err(net, S)
        cp.append([stage, k, e])
        if s is None and e <= S["tau"]:
            s = (k, 0) if stage == "adam" else (T5.ADAM_STEPS, k)
        return math.isfinite(e)
    opt = torch.optim.Adam(net.parameters(), lr=T5.ADAM_LR)
    for k in range(1, T5.ADAM_STEPS + 1):
        t0 = time.perf_counter()
        opt.zero_grad()
        loss().backward()
        opt.step()
        tt += time.perf_counter() - t0
        if k % EVERY == 0 and not check("adam", k):
            return cp, s, tt, "nan"
    opt = torch.optim.LBFGS(net.parameters(), **T5.LBFGS_KW)

    def closure():
        opt.zero_grad()
        lv = loss()
        lv.backward()
        return lv
    for k in range(1, T5.LBFGS_CALLS + 1):
        t0 = time.perf_counter()
        opt.step(closure)
        tt += time.perf_counter() - t0
        if not check("lbfgs", k):
            return cp, s, tt, "nan"
    return cp, s, tt, "ok"


def run_seed(S, cfg, var, seed):
    t0, er, npar, e0 = time.time(), None, None, None
    try:
        net = N.build(S, cfg, var, seed)
        npar, e0 = sum(p.numel() for p in net.parameters() if p.requires_grad), C.err(net, S)
        cp, s, tt, st = train(net, S)
    except Exception as ex:                                # noqa: BLE001
        cp, s, tt, st, er = [], None, None, "error", repr(ex)
    E = cp[-1][2] if cp else math.nan
    return dict(seed=seed, E=E, E_init=e0, status=st, fail=st != "ok" or not E < N.FAIL, error=er,
                reached=s is not None, s_adam=s and s[0], k_lbfgs=s and s[1], n_params=npar, t_train=tt,
                t_wall=time.time() - t0, checkpoints=cp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, choices=list(C.CFG1) + list(C.CFG2))
    ap.add_argument("--var", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    if a.timing:
        import ec2_timing
        return ec2_timing.main(a.cfg, a.var)
    S = C.setup(a.cfg)
    d = S["d"]
    seeds = a.seeds or C.SEEDS[d]
    for v in a.var or (C.VAR1 if d == 1 else C.VAR2):
        part = "%s_%s" % (a.cfg, v)
        out = C.RAW / (("probe/EC2-probe-%s.json" if a.probe else "EC2-%s.json") % part)
        D = json.load(open(out)) if out.exists() else {}
        if D and not D["partial"]:
            print("SKIP %s (done)" % out.name)
            continue
        recs = D.get("records", [])
        for sd in [x for x in seeds if x not in {r["seed"] for r in recs}]:
            r = run_seed(S, a.cfg, v, sd)
            recs.append(r)
            print("%s seed %d: E=%.3g tau=%.3g reached=%s s_adam=%s k_L=%s %s n_par=%s t_train=%.1fs t=%.1fs %s"
                  % (part, sd, r["E"], S["tau"], r["reached"], r["s_adam"], r["k_lbfgs"], r["status"],
                     r["n_params"], r["t_train"] or 0, r["t_wall"], r["error"] or ""), flush=True)
            D = dict(exp="EC2", part=part, cfg=a.cfg, arch="[1,1]" if d == 1 else "[2,R,1]", variant=v,
                     replicate_kind="seeds", seeds=seeds, tau=S["tau"], tau_src=S["tau_src"],
                     theta=C.theta_hat(a.cfg) if v == "spec_hat" else None, protocol=N.protocol(d, EVERY),
                     partial=len(recs) < len(seeds), summary=N.summary(recs),
                     stamp=C.stamp(" ".join(["run_ec2.py"] + sys.argv[1:]), ",".join(map(str, seeds))),
                     records=recs)
            json.dump(D, open(out, "w"), indent=1)
        print("WROTE %s %s" % (out.name, json.dumps(D["summary"])[:300]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
