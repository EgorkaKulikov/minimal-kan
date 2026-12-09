"""Affine covariance of the normalized basis over widely different physical scales."""
import pytest
import torch

from minimal_kan import basis as B

DT = torch.float64
FAMILIES = {
    "B": lambda s: B.Poly(),
    "T": lambda s: B.LocalTrig(1.3/s),
    "H": lambda s: B.LocalHyp(.8/s),
    "EP": lambda s: B.ExpPair(.7/s, 1.9/s),
    "TE": lambda s: B.TExp(12./s),
    "ET": lambda s: B.ExpTrig(.4/s, 1.4/s),
    "rates": lambda s: B.ExpRates(.7/s, 1.9/s),
    "damped": lambda s: B.DampedTrig(.4/s, 1.4/s),
}


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("scale,offset", [(2.**-80, 0.), (2.**-20, -16.), (1., 16.),
                                          (2.**20, 16.), (2.**80, 0.)])
def test_affine_covariance_of_values_and_derivatives(family, scale, offset):
    # Dyadic knots and evaluation points avoid a changed grid due to rounding.
    x = torch.tensor([0., 1/32, 1/8, 3/8, 7/8, 1.], dtype=DT)
    t = torch.arange(65, dtype=DT)/64
    reference = B.MinimalSplineBasis(x, FAMILIES[family](1.))
    actual = B.MinimalSplineBasis((x+offset)*scale, FAMILIES[family](scale))
    for d in (0, 1, 2):
        k, vals = actual.sparse((t+offset)*scale, d)
        kr, vr = reference.sparse(t, d)
        assert torch.equal(k, kr)
        normalized = vals * scale**d
        assert torch.isfinite(normalized).all()
        torch.testing.assert_close(normalized, vr, atol=2e-8, rtol=2e-9)
        torch.testing.assert_close(normalized.sum(-1), torch.full_like(t, float(d == 0)),
                                   atol=2e-8, rtol=0)
