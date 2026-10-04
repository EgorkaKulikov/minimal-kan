import sys; sys.path.insert(0, "src")
import torch
from kan2 import (MinimalSplineBasis, TExp, ExpTrig, Trig, Poly, make_qi, EdgeSpec, KAN2,
                  CubicBSplineBasis, fit_edge, grids)

x = grids.shishkin_left(16, 1e-3)                      # Shishkin grid on [0,1], refined at x=0
te = TExp(1000.0)                                      # generator (1, t, e^{-1000 t})
B = MinimalSplineBasis(x, te)                          # Wronskian is checked on construction
t = torch.linspace(0, 1, 2001, dtype=torch.float64)
print("TE basis:", tuple(B.eval(t).shape), "max|sum-1|:", float((B.eval(t).sum(-1) - 1).abs().max()))

f = lambda s: 1 + s - torch.exp(-1000 * s)            # boundary layer of width 1e-3 at x=0
for name, basis in [("TE(1000)", MinimalSplineBasis(x, TExp(1000.0))),
                    ("B on Shishkin", MinimalSplineBasis(x, Poly())),
                    ("cubic B-spline", CubicBSplineBasis(15, 0.0, 1.0))]:
    c, _ = fit_edge(basis, t, f(t))                    # direct least squares for one edge
    err = (basis.eval(t) @ c - f(t)).abs().max()
    print(f"{name:15s} n_basis={basis.n_basis:2d}  max error={float(err):.2e}")

Q = make_qi("theta", MinimalSplineBasis(grids.uniform(10, -1.0, 1.0), ExpTrig(0.5, 3.0)))
print("theta QI:", tuple(Q.matrix().shape), "points:", Q.points().numel())

spec = EdgeSpec(Trig(2.0), n=8, param="nodal", qi_kind="theta")   # edges stored as nodal values
net = KAN2([2, 3, 1], spec)
z = torch.rand(5, 2, dtype=torch.float64) * 2 - 1
print("KAN2 output:", tuple(net(z).shape), "trainable:", sum(p.numel() for p in net.parameters()))
