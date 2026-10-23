import torch
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis
from minimal_kan.core.kan_layer import MinimalSplineKANLayer
from minimal_kan.core.lsq_fit import lsq_fit_edge

trig = BasisConfig(family="T", n=10, gamma=4.0)        # generator (1, sin 4t, cos 4t)
hyp = BasisConfig(family="H", n=10, p=3.0, q=3.0)      # generator (1, sh 3t, ch 3t)
t = torch.linspace(-1, 1, 5, dtype=torch.float64)
w = MinimalSplineBasis(trig).basis(t)                  # (5, n+2) basis values
print("basis:", tuple(w.shape), "partition of unity:", w.sum(-1).tolist())

layer = MinimalSplineKANLayer(n_in=2, n_out=3, cfg=[trig, hyp])  # one generator per input
x = torch.rand(4, 2, dtype=torch.float64) * 2 - 1
print("layer output:", tuple(layer(x).shape), "trainable:", layer.n_trainable())

f = lambda t: 1 + torch.sin(4 * t) - 0.5 * torch.cos(4 * t)     # lies in the T-space
print(lsq_fit_edge(trig, f))                                    # direct least squares
print(lsq_fit_edge(BasisConfig(family="B", n=10), f))           # quadratic B-splines
