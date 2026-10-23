# -*- coding: utf-8 -*-
"""Scout E: training stability vs per-edge size P (exploratory). One job per call: args = target arch P method lr seed steps."""
import os, sys, json, time, math
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
torch.set_num_threads(1)
from minimal_spline_basis import BasisConfig
from kan_model import MinimalSplineKAN
from init_schemes import InitConfig
from grant_bench import edges_own as eo, methods as M
import numpy as np
# Targets copied from grant_bench.targets12 (add2d_harm_exp, comp2d_harm) to avoid importing a module
# that a parallel task edits; normalised to sup|f| = 1 on [-1,1]^2 as there.
_RAW = {"add2d_harm_exp": lambda X: np.sin(6 * X[:, 0]) + np.exp(1.5 * X[:, 1]),
        "comp2d_harm": lambda X: np.sin(3.0 * (X[:, 0] + X[:, 1] ** 2))}
def _scale(f):
    g = np.linspace(-1.0, 1.0, 801); A, B = np.meshgrid(g, g, indexing="ij")
    return float(np.max(np.abs(f(np.stack([A.ravel(), B.ravel()], axis=1)))))
class _T:
    def __init__(self, f): self.f, self.s = f, _scale(f)
    def __call__(self, X): return self.f(X) / self.s
class T:
    @staticmethod
    def get(name): return _T(_RAW[name])
from grant_bench.edges_ext import EffKANNet
DT = torch.float64

def build(method, widths, P):
    if method == "ms":
        n = P - 2
        sigma, _, _ = M.own_sigma("phi_hat", {"family": "T", "gamma": 3}, n)
        return MinimalSplineKAN(widths, BasisConfig("T", n=n, gamma=3.0), use_base=False,
                                init=InitConfig(scheme="coef", sigma=sigma))
    if method == "bspl":
        return EffKANNet(widths, grid_size=P - 3, spline_order=3, grid_range=(-1.0, 1.0), base=False).to(DT)
    pairs = list(zip(widths[:-1], widths[1:]))
    if method == "cheb":
        return eo.Stack([eo.ChebLayer(i, o, P - 1, 1.0, True, 1.0) for i, o in pairs])
    if method == "fourier":
        return eo.Stack([eo.FourierLayer(i, o, max(1, P // 2), math.pi, False) for i, o in pairs])
    if method == "rbf":
        return eo.Stack([eo.RBFLayer(i, o, P, 1.0, (-2.0, 2.0), False, layernorm=False) for i, o in pairs])
    raise ValueError(method)

def main(target, arch, P, method, lr, seed, steps):
    widths = [2, 1] if arch == "L1" else [2, 5, 1]
    t = T.get(target)
    g = torch.Generator().manual_seed(101)
    X = 2 * torch.rand(1024 + 4096, 2, generator=g, dtype=DT) - 1
    Y = torch.as_tensor(t(X.numpy()), dtype=DT)[:, None]
    xtr, ytr, xte, yte = X[:1024], Y[:1024], X[1024:], Y[1024:]
    torch.manual_seed(seed)
    model = build(method, widths, P)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gn, losses = [], []
    best, best_state, div = math.inf, None, False
    t0 = time.process_time()
    for s in range(steps):
        opt.zero_grad()
        loss = ((model(xtr) - ytr) ** 2).mean()
        if not torch.isfinite(loss):
            div = True; break
        loss.backward()
        g2 = math.sqrt(sum(float((p.grad ** 2).sum()) for p in model.parameters() if p.grad is not None))
        gn.append(g2); lv = float(loss); losses.append(lv)
        if lv < best:
            best = lv; best_state = [p.detach().clone() for p in model.parameters()]
        opt.step()
    cpu = time.process_time() - t0
    with torch.no_grad():
        fin = float(torch.sqrt(((model(xte) - yte) ** 2).mean())) if not div else float("nan")
        if best_state is not None:
            for p, b in zip(model.parameters(), best_state):
                p.copy_(b)
            bst = float(torch.sqrt(((model(xte) - yte) ** 2).mean()))
        else:
            bst = float("nan")
    if not div and losses and losses[-1] > 10 * losses[0]:
        div = True
    g0 = sorted(gn[:50])[len(gn[:50]) // 2] if gn else float("nan")
    rec = {"target": target, "arch": arch, "P": P, "method": method, "lr": lr, "seed": seed, "steps": steps,
           "diverged": div, "test_final": fin, "test_best": bst, "loss0": losses[0] if losses else None,
           "loss_last": losses[-1] if losses else None, "gn_blowup": (max(gn) / g0) if gn and g0 > 0 else None,
           "gn_max": max(gn) if gn else None, "cpu_s": cpu,
           "nparams": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    print(json.dumps(rec), flush=True)

if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), a[3], float(a[4]), int(a[5]), int(a[6]))
