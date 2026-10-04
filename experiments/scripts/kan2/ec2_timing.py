"""EC2-t (plan p2): step times. Strictly sequential, 1 thread (deviation from A-5 declared), warm-up 3
(discarded), 20 repeats, variants interleaved round-robin; repeat = 50 Adam steps (time per step) + 1 LBFGS
step call (persistent optimizers, init seed 1). Refused if other run_ec/run_es/run_eq processes exist.
t_tol = s_adam t_A + k_L t_L from medians and raw/EC2-<cfg>_<var>.json (if present). H-EC2a: spec/B."""
import json, os, statistics as stt, subprocess, sys, time
import torch
import ec2_common as C
import ec2_nets as N
T5 = C.T5
WARM, REP, BLOCK = 3, 20, 50
ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
       "TORCH_NUM_THREADS")


def others():
    anc, p = set(), os.getpid()
    while p > 1:
        anc.add(p)
        q = subprocess.run(["ps", "-o", "ppid=", "-p", str(p)], capture_output=True, text=True).stdout.strip()
        p = int(q) if q else 1
    out = subprocess.run(["pgrep", "-f", "run_ec|run_es|run_eq"], capture_output=True, text=True).stdout.split()
    return [int(x) for x in out if int(x) not in anc]


def t_tol(cfg, v, tA, tL):
    f = C.RAW / ("EC2-%s_%s.json" % (cfg, v))
    if not f.exists():
        return None
    D = json.load(open(f))
    t = [r["s_adam"] * tA + r["k_lbfgs"] * tL for r in D["records"] if r["reached"]]
    return dict(partial=D["partial"], n=len(D["records"]), n_reached=len(t), per_seed=t,
                median=stt.median(t) if t else None)


def loss(net, X, y):
    return torch.mean((net(X).reshape(-1) - y) ** 2)


def main(cfg, vs):
    torch.set_num_threads(1)
    o = others()
    if o:
        print("REFUSED: other processes match pgrep -f 'run_ec|run_es|run_eq': %s" % o, file=sys.stderr)
        return 4
    out = C.RAW / ("EC2t-%s.json" % cfg)
    if out.exists():
        print("SKIP %s (done)" % out.name)
        return 0
    S = C.setup(cfg)
    X, y = S["Xtr"], S["ytr"]
    vs = vs or (C.VAR1 if S["d"] == 1 else C.VAR2)
    st = {}
    for v in vs:
        nA, nL = N.build(S, cfg, v, 1), N.build(S, cfg, v, 1)
        st[v] = dict(n=(nA, nL), o=(torch.optim.Adam(nA.parameters(), lr=T5.ADAM_LR),
                                    torch.optim.LBFGS(nL.parameters(), **T5.LBFGS_KW)), tA=[], tL=[], ev=[])
    for i in range(WARM + REP):
        for v in vs:
            (nA, nL), (oA, oL) = st[v]["n"], st[v]["o"]
            t0 = time.perf_counter()
            for _ in range(BLOCK):
                oA.zero_grad()
                loss(nA, X, y).backward()
                oA.step()
            t1 = time.perf_counter()

            def cl():
                oL.zero_grad()
                lv = loss(nL, X, y)
                lv.backward()
                return lv
            e0 = oL.state[oL._params[0]].get("func_evals", 0)
            oL.step(cl)
            t2 = time.perf_counter()
            if i >= WARM:
                st[v]["tA"].append((t1 - t0) / BLOCK)
                st[v]["tL"].append(t2 - t1)
                st[v]["ev"].append(oL.state[oL._params[0]]["func_evals"] - e0)
    res = {}
    for v in vs:
        s = st[v]
        tA, tL = stt.median(s["tA"]), stt.median(s["tL"])
        res[v] = dict(med_t_adam=tA, med_t_lbfgs=tL, med_t_eval=stt.median(a / max(b, 1) for a, b in
                                                                          zip(s["tL"], s["ev"])),
                      t_adam=s["tA"], t_lbfgs=s["tL"], func_evals=s["ev"], t_tol=t_tol(cfg, v, tA, tL))
    h = None
    if "spec" in res and "B" in res:
        r = res["spec"]["med_t_adam"] / res["B"]["med_t_adam"]
        h = dict(ratio_adam=r, ratio_lbfgs_eval=res["spec"]["med_t_eval"] / res["B"]["med_t_eval"],
                 refuted=(r > 1.10) if S["d"] == 2 else None)
    D = dict(exp="EC2-t", cfg=cfg, replicate_kind="timing", warmup=WARM, repeats=REP, adam_block=BLOCK,
             order="round-robin", torch_num_threads=torch.get_num_threads(),
             env={k: os.environ.get(k) for k in ENV}, other_processes_after=others(), H_EC2a=h, results=res,
             stamp=C.stamp("run_ec2.py --timing --cfg " + cfg, "1 (init seed)"))
    json.dump(D, open(out, "w"), indent=1)
    print("WROTE %s H_EC2a=%s others_after=%s" % (out.name, json.dumps(h), D["other_processes_after"]))
    return 0
