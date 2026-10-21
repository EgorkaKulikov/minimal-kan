# -*- coding: utf-8 -*-
"""Scout C, forward-only (inference) CPU time and memory per sample, K in {8, 64, 512, 1024}."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src"))
import torch
torch.set_num_threads(1)
sys.argv = [sys.argv[0], "8"]
import importlib.util
spec = importlib.util.spec_from_file_location("st", os.path.join(os.path.dirname(__file__), "scoutC_time.py"))
DT = torch.float64
from minimal_spline_basis import BasisConfig
from kan_layer import MinimalSplineKANLayer
from grant_bench import edges_own as eo
from efficient_kan import KANLinear
import math
def make(m, K):
    if m == "ms_sparse": return MinimalSplineKANLayer(2, 1, BasisConfig("T", n=K - 2, gamma=1.0, eval_mode="sparse"))
    if m == "bspl_effkan": return KANLinear(2, 1, grid_size=K - 3, spline_order=3, grid_range=[-1, 1]).to(DT)
    if m == "cheb": return eo.ChebLayer(2, 1, K - 1, 1.0, True, 1.0)
    if m == "fourier": return eo.FourierLayer(2, 1, max(1, K // 2), math.pi, False)
    if m == "rbf": return eo.RBFLayer(2, 1, K, 1.0, (-1.0, 1.0), False, layernorm=False)
x = (2 * torch.rand(4096, 2, dtype=DT) - 1) * 0.999
rows = []
for K in (8, 64, 512, 1024):
    for m in ("ms_sparse", "bspl_effkan", "cheb", "fourier", "rbf"):
        lay = make(m, K)
        with torch.no_grad():
            for _ in range(3): lay(x)
            ts = []
            for _ in range(15):
                c0 = time.process_time(); lay(x); ts.append(time.process_time() - c0)
        ts.sort(); rows.append({"K": K, "method": m, "cpu_fwd_s": ts[7]})
    print(K, {r["method"]: round(r["cpu_fwd_s"] * 1e3, 2) for r in rows if r["K"] == K}, flush=True)
json.dump(rows, open(os.path.join(os.path.dirname(__file__), "raw", "scoutC_fwd.json"), "w"), indent=1)
print("DONE")
