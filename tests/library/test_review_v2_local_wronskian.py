"""NU-02: the local frames LocalHyp / LocalTrig / Reparam* are admissible at large kappa*h."""
import pytest
import torch

import minimal_kan.nn as N
from minimal_kan.basis import LocalHyp, MinimalSplineBasis, reference
from minimal_kan.fit import ReparamHyp

DT = torch.float64


@pytest.mark.reference
@pytest.mark.parametrize("kh", [4.0, 8.0])
def test_localhyp_large_kappa_h_is_accepted_and_exact(kh):
    n, a, b = 8, -1.0, 1.0
    kappa = kh * n / (b - a)
    B = MinimalSplineBasis.uniform(n, a, b, LocalHyp(kappa))
    assert B.wronskian_report["status"] == "ok"
    x = B.x.tolist()
    ks = [k for k in range(n) for _ in range(3)]
    ts = [x[k] + s * (x[k + 1] - x[k]) for k in range(n) for s in (0.1, 0.5, 0.9)]
    ref = torch.tensor(reference.basis_values("H", (kappa, kappa), x, ks, ts), dtype=DT)
    lib = B.eval_on(torch.tensor(ts, dtype=DT), torch.tensor(ks))
    assert float((lib - ref).abs().max()) <= 1e-12


def test_localhyp_far_from_origin_is_accepted():
    MinimalSplineBasis(torch.linspace(9.0, 10.0, 9, dtype=DT), LocalHyp(20.0))   # kappa*h = 2.5


@pytest.mark.parametrize("kh", [4.0, 8.0])
def test_reparamhyp_large_kappa_h_is_accepted(kh):
    # the working range bounds kappa*h_ref < pi; the grid step 0.25 is larger: kappa*0.25 = kh
    h_ref = 2.5 * 0.25 / kh
    B = MinimalSplineBasis.uniform(8, -1.0, 1.0, ReparamHyp(2.5, h_ref))
    assert B.wronskian_report["status"] == "ok"


@pytest.mark.parametrize("p", [20.0, 64.0, 128.0])
def test_kanlinear_family_h_large_kappa_h(p):
    K = N.KANLinear(1, 2, grid_size=32, family="H", p=p)      # kappa*h = p/16
    y = K(torch.linspace(-1, 1, 11, dtype=DT).unsqueeze(-1))
    assert torch.isfinite(y).all()
