"""Other generating spaces, quasi-interpolation and a KAN with nodal edges (minimal_kan.basis/nn/fit)."""
import numpy as np
import torch

from minimal_kan.baselines import BSplineBasis
from minimal_kan.basis import ExpTrig, MinimalSplineBasis, Poly, TExp, Trig, grid
from minimal_kan.fit import evaluate, fit_edge, make_qi
from minimal_kan.nn import KAN, EdgeSpec

x = grid.shishkin_left(16, 1e-3)                       # Shishkin grid on [0,1], refined at x=0
B = MinimalSplineBasis(x, TExp(1000.0))                # generator (1, t, e^{-1000 t}); Wronskian checked
t = torch.linspace(0, 1, 2001, dtype=torch.float64)
print("TE basis:", tuple(B.dense(t).shape), "max|sum-1|:", float((B.dense(t).sum(-1) - 1).abs().max()))


def f(s):
    return 1 + s - torch.exp(-1000 * s)               # boundary layer of width 1e-3 at x=0


for name, basis in [("TE(1000)", MinimalSplineBasis(x, TExp(1000.0))),
                    ("B on Shishkin", MinimalSplineBasis(x, Poly())),
                    ("cubic B-spline", BSplineBasis(15, 3, 0.0, 1.0))]:
    c, _ = fit_edge(basis, t, f(t))                    # direct least squares for one edge
    err = np.abs(np.asarray(evaluate(basis, c, t)) - f(t).numpy()).max()
    print(f"{name:15s} n_basis={basis.n_basis:2d}  max error={float(err):.2e}")

Q = make_qi("theta", MinimalSplineBasis(grid.uniform(10, -1.0, 1.0), ExpTrig(0.5, 3.0)))
print("theta QI:", tuple(Q.matrix().shape), "points:", Q.points().numel())

spec = EdgeSpec(Trig(2.0), n=8, param="nodal", qi_kind="theta")   # edges stored as nodal values
net = KAN([2, 3, 1], spec)
z = torch.rand(5, 2, dtype=torch.float64) * 2 - 1
print("KAN output:", tuple(net(z).shape), "trainable:", net.n_trainable())
