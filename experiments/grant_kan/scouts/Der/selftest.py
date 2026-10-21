"""Derivative columns vs central differences, all kinds; lattice check."""
import numpy as np
from grant_bench import edges12 as E
import dercore as D
print(D.check_lattice())
t = np.linspace(-0.97, 0.97, 301); h = 1e-6
specs = [E.spec("ms", 20, family="T", gamma=4.0), E.spec("ms", 20, family="ET", mu=0.5, gamma=1.2),
         E.spec("ms", 20, family="EP", l1=-0.5, l2=-1.5), E.spec("ms", 20, family="B"),
         E.spec("ms", 20, family="H", p=2.0),
         E.spec("bspl", 20, k=3), E.spec("cheb", 20), E.spec("fourier", 21, period=2.3),
         E.spec("rbf", 20, width_ratio=1.0)]
for s in specs:
    d = D.feats(s, t, 1); fd = (D.feats(s, t + h) - D.feats(s, t - h)) / (2 * h)
    print(s.describe(), float(np.max(np.abs(d - fd)) / max(1.0, np.max(np.abs(d)))))
    assert np.allclose(D.feats(s, t), E.features(s, t), atol=1e-12)
for nm in D.TARGETS:
    f, d = D.target(nm, t); fd = (D.target(nm, t + h)[0] - D.target(nm, t - h)[0]) / (2 * h)
    print(nm, float(np.max(np.abs(d - fd))), float(np.max(np.abs(D.target(nm, D._DENSE)[0]))))
