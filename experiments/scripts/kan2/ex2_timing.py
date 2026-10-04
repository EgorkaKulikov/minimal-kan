# -*- coding: utf-8 -*-
"""EX2-t (plan -EX-p3 item 3; as EC2-t): one process, 1 thread, warm-up 3, REP repeats (20), variants round-robin;
repeat = 50 Adam steps + 1 LBFGS step call (init seed 1). Refused if other experiment processes run (pgrep PAT);
ps snapshot (CPU>5 %) before/after recorded. t_tol = s_adam t_A + k_L t_L (medians) from raw/EX2-EX2_train_*.json."""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import os
import sys
os.environ.update({k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                    "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS")})
import argparse, json, statistics as stt, subprocess, time  # noqa: E401,E402
from pathlib import Path                                   # noqa: E402
import torch                                               # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex2_common as X2                                    # noqa: E402
from ec2_timing import loss, WARM, REP, BLOCK, ENV         # noqa: E402
PAT = "run_ec|run_es|run_eq|run_ex|ex3_|ex_probe|ex1_forecast|ex2_stlsq"
RAW, T5 = _P.RAW, X2.C.T5


def others():
    anc, p = set(), os.getpid()
    while p > 1:
        anc.add(p)
        q = subprocess.run(["ps", "-o", "ppid=", "-p", str(p)], capture_output=True, text=True).stdout.strip()
        p = int(q) if q else 1
    out = subprocess.run(["pgrep", "-f", PAT], capture_output=True, text=True).stdout.split()
    return [int(x) for x in out if int(x) not in anc]


def busy():
    r = subprocess.run(["ps", "-Ao", "pid=,pcpu=,comm="], capture_output=True, text=True).stdout.splitlines()
    return [x.strip()[:120] for x in r if x.split() and int(x.split()[0]) != os.getpid() and float(x.split()[1]) > 5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="EX2t_ET15")
    ap.add_argument("--target", default=X2.TS)
    ap.add_argument("--vars", nargs="+")
    ap.add_argument("--rep", type=int, default=REP)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(1)
    o = others()
    if o:
        print("REFUSED: other experiment processes %s" % o, file=sys.stderr)
        return 4
    out = Path(a.out) if a.out else RAW / "EX2-timing.json"
    if out.exists():
        print("SKIP %s (done)" % out.name)
        return 0
    before, S = busy(), X2.setup(a.target, (1,))
    X, y, vs, st = S["Xtr"], S["ytr"], a.vars or X2.VARS, {}
    for v in vs:
        nA, nL = X2.build(S, v, 1), X2.build(S, v, 1)
        st[v] = dict(n=(nA, nL), o=(torch.optim.Adam(nA.parameters(), lr=T5.ADAM_LR),
                                    torch.optim.LBFGS(nL.parameters(), **T5.LBFGS_KW)), tA=[], tL=[])
    for i in range(WARM + a.rep):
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
            oL.step(cl)
            t2 = time.perf_counter()
            if i >= WARM:
                st[v]["tA"].append((t1 - t0) / BLOCK)
                st[v]["tL"].append(t2 - t1)
    tr = [r for f in sorted(RAW.glob("EX2-EX2_train_*.json")) for r in json.load(open(f))["records"]]
    res = {}
    for v in vs:
        tA, tL = stt.median(st[v]["tA"]), stt.median(st[v]["tL"])
        tt = [r["s_adam"] * tA + r["k_lbfgs"] * tL for r in tr if r["variant"] == v and r.get("reached")]
        res[v] = dict(med_t_adam=tA, med_t_lbfgs=tL, t_adam=st[v]["tA"], t_lbfgs=st[v]["tL"], t_tol=tt,
                      t_tol_median=stt.median(tt) if tt else None,
                      t_tol_pre=[r["s_pre"][0] * tA + r["s_pre"][1] * tL for r in tr if r["variant"] == v and r.get("s_pre")])
        print("%s tA=%.3fms tL=%.2fms t_tol_med=%s" % (v, tA * 1e3, tL * 1e3, res[v]["t_tol_median"]), flush=True)
    oth = others()
    D = dict(exp="EX2-t", target=a.target, replicate_kind="timing", warmup=WARM, repeats=a.rep, adam_block=BLOCK,
             order="round-robin", torch_num_threads=torch.get_num_threads(), env={k: os.environ.get(k) for k in ENV},
             ps_before=before, ps_after=busy(), other_processes_after=oth, valid=not oth, results=res)
    json.dump(D, open(out, "w"), indent=1)
    print("WROTE %s valid=%s ps_before=%d" % (out, D["valid"], len(before)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
