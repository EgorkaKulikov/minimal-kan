"""AR-6 / CL-11: one family factory in common; the suite factories delegate to it with unchanged output."""
import re
from pathlib import Path

import pytest
import torch

import minimal_kan_bench
from minimal_kan import basis as MB
from minimal_kan_bench.common import families as FA

PKG = Path(minimal_kan_bench.__file__).resolve().parent
T = torch.linspace(-0.9, 0.9, 7, dtype=torch.float64)


def _same(g1, g2):
    for d in (0, 1, 2):
        assert torch.equal(g1.phi(T, d), g2.phi(T, d))


def test_factory_matches_library_constructors():
    _same(FA.generating("B"), MB.Poly())
    _same(FA.generating("T", {"gamma": 3.0}), MB.LocalTrig(3.0))
    _same(FA.generating("T", {"gamma": 3.0}, frame="classical"), MB.Trig(3.0))
    _same(FA.generating("H", {"kappa": 2.0}), MB.LocalHyp(2.0))
    _same(FA.generating("H", {"p": 2.0, "q": 2.0}), MB.LocalHyp(2.0))          # alias p -> kappa
    _same(FA.generating("H", {"kappa": 2.0}, frame="classical"), MB.Hyp(2.0, 2.0))
    _same(FA.generating("EP", {"l1": -1.0, "l2": -3.0}), MB.ExpRates(-1.0, -3.0))
    _same(FA.generating("ET", {"mu": 1.0, "gamma": 3.0}), MB.DampedTrig(1.0, 3.0))


def test_suite_factories_delegate_unchanged():
    from minimal_kan_bench.suites.approx_e import _bs_measure, _fit
    from minimal_kan_bench.suites.layers_e import _e13, _edges
    from minimal_kan_bench.suites.timing_e import _e14_models, _t12c_layers
    from minimal_kan_bench.suites.training_e import _e4_fit, _e8_fit
    _same(_fit.generating({"family": "H", "kappa": 3.0}), MB.LocalHyp(3.0))
    _same(_edges.generating("T", 4.0), MB.LocalTrig(4.0))
    _same(_e13.generating("H", 1.5), MB.LocalHyp(1.5))
    _same(_e4_fit.generating("T", 2.0), MB.LocalTrig(2.0))
    _same(_e8_fit.generating8("B", None), MB.Poly())
    _same(_t12c_layers.generating("H", {"p": 2.0, "q": 2.0}), MB.LocalHyp(2.0))
    _same(_e14_models.generating("B_ctrl", 4.0, 3.0), MB.Poly())
    _same(_e14_models.generating("H", 4.0, 3.0), MB.LocalHyp(3.0))
    h = 2.0 / 10
    _same(_bs_measure.generating("T", 10, 0.5, frame="classical"), MB.Trig(0.5 / h))
    with pytest.raises(ValueError, match="unknown family"):
        _e4_fit.generating("Q", 1.0)


def test_missing_shape_named():
    with pytest.raises(ValueError, match="gamma"):
        FA.generating("T", {"kappa": 1.0})


def test_no_handwritten_family_chain_in_suites():
    chain = re.compile(r"return MB\.LocalTrig\(|return MB\.LocalHyp\(")
    bad = [str(f.relative_to(PKG)) for f in (PKG / "suites").rglob("*.py")
           if chain.search(f.read_text(encoding="utf-8"))]
    assert not bad, f"family factory duplicated outside common.families: {bad}"


def test_shared_harmonic_target_unchanged():
    from minimal_kan_bench.suites.approx_e import _targets as AT
    from minimal_kan_bench.suites.layers_e import _e13
    x = torch.rand(50, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    ref = torch.sin(8.0 * x[..., 0]) + torch.cos(8.0 * x[..., 1])
    assert torch.equal(AT._add_harm(x), ref)
    assert torch.equal(_e13.t_harm(x), ref / 2.0)
