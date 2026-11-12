"""Quick start: a minimal-spline basis, a KAN layer and direct least squares (minimal_kan.basis/nn/fit)."""
import torch

from minimal_kan.basis import Hyp, MinimalSplineBasis, Poly, Trig, grid
from minimal_kan.fit import lsq_fit_function
from minimal_kan.nn import EdgeSpec, KANLayer

nodes = grid.uniform(10, -1.0, 1.0)
trig = MinimalSplineBasis(nodes, Trig(4.0))            # generator (1, sin 4t, cos 4t)
t = torch.linspace(-1, 1, 5, dtype=torch.float64)
w = trig.dense(t)                                      # (5, n+2) basis values
print("basis:", tuple(w.shape), "partition of unity:", w.sum(-1).tolist())

edges = [EdgeSpec(Trig(4.0), n=10), EdgeSpec(Hyp(3.0, 3.0), n=10)]   # one generator per input
layer = KANLayer(2, 3, edges)
x = torch.rand(4, 2, dtype=torch.float64) * 2 - 1
print("layer output:", tuple(layer(x).shape), "trainable:", layer.n_trainable())


def f(s):
    return 1 + torch.sin(4 * s) - 0.5 * torch.cos(4 * s)   # lies in the T-space


print(lsq_fit_function(trig, f))                                  # direct least squares
print(lsq_fit_function(MinimalSplineBasis(nodes, Poly()), f))     # quadratic B-splines
