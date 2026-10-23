# -*- coding: utf-8 -*-
"""Scout C: wall/CPU time of forward+backward of one KAN layer [2,1] vs K (exploratory)."""
import os, sys, json, time, math
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
torch.set_num_threads(1)
from minimal_spline_basis import BasisConfig
from kan_layer import MinimalSplineKANLayer
from grant_bench import edges_own as eo
from efficient_kan import KANLinear

DT = torch.float64
B = 4096
KS = [int(k) for k in (sys.argv[1].split(",") if len(sys.argv) > 1 else "8,16,32,64,128,256,512,1024".split(","))]
REP = 20
torch.manual_seed(0)
x = (2 * torch.rand(B, 2, dtype=DT) - 1) * 0.999
y = torch.randn(B, 1, dtype=DT)

def make(method, K):
    if method == "ms_sparse":
        return MinimalSplineKANLayer(2, 1, BasisConfig("T", n=K - 2, gamma=1.0, eval_mode="sparse"))
    if method == "ms_dense":
        return MinimalSplineKANLayer(2, 1, BasisConfig("T", n=K - 2, gamma=1.0, eval_mode="dense"))
    if method == "bspl_effkan":
        lay = KANLinear(2, 1, grid_size=K - 3, spline_order=3, grid_range=[-1, 1]).to(DT)
        return lay
    if method == "cheb":
        return eo.ChebLayer(2, 1, K - 1, 1.0, True, 1.0)
    if method == "fourier":
        return eo.FourierLayer(2, 1, max(1, K // 2), math.pi, False)
    if method == "rbf":
        return eo.RBFLayer(2, 1, K, 1.0, (-1.0, 1.0), False, layernorm=False)
    raise ValueError(method)

METHODS = ["ms_sparse", "ms_dense", "bspl_effkan", "cheb", "fourier", "rbf"]

def one(lay):
    for p in lay.parameters():
        p.grad = None
    out = lay(x)
    loss = ((out - y) ** 2).mean()
    loss.backward()

def timeit(lay):
    for _ in range(3):
        one(lay)
    w, c = [], []
    for _ in range(REP):
        t0, c0 = time.perf_counter(), time.process_time()
        one(lay)
        w.append(time.perf_counter() - t0); c.append(time.process_time() - c0)
    w.sort(); c.sort()
    return w[REP // 2], c[REP // 2]

rows = []
for K in KS:
    lays = {m: make(m, K) for m in METHODS}
    for r in range(2):  # interleave twice
        for m in METHODS:
            wt, ct = timeit(lays[m])
            rows.append({"K": K, "method": m, "round": r, "wall_s": wt, "cpu_s": ct,
                         "nparams": sum(p.numel() for p in lays[m].parameters() if p.requires_grad),
                         "load": os.getloadavg()[0]})
    print(K, {rr["method"]: round(rr["cpu_s"] * 1e3, 2) for rr in rows if rr["K"] == K and rr["round"] == 1}, flush=True)
out = os.path.join(os.path.dirname(__file__), "raw", "scoutC_time_%s.json" % "-".join(map(str, KS)))
json.dump(rows, open(out, "w"), indent=1)
print("DONE", out)
