"""A diagnostic must not reject a valid local basis when the global W overflows."""
import math

import pytest
import torch

from minimal_kan.basis import DampedTrig, ExpPair, ExpRates, ExpTrig, MinimalSplineBasis, TExp

DT = torch.float64


@pytest.mark.parametrize("make,shift", [
    (lambda: TExp(3), -300),
    (lambda: ExpPair(2, 3), -300),
    (lambda: ExpTrig(2, 1), -300),
    (lambda: ExpRates(2, 3), 300),
    (lambda: DampedTrig(-2, 1), 300),
])
def test_log_wronskian_overflow_does_not_change_local_basis(make, shift):
    # Dyadic coordinates make the shifted and unshifted cell widths identical.
    nodes = torch.tensor([0., .125, .375, .75, 1.], dtype=DT)
    t = torch.arange(65, dtype=DT)/64
    expected = MinimalSplineBasis(nodes, make())
    actual = MinimalSplineBasis(nodes+shift, make())
    report = actual.wronskian_report
    assert report["status"] == "ok"
    assert math.isfinite(report["log_min_abs"]) and report["log_min_abs"] > 710
    assert report["min_abs"] == math.inf
    for d in (0, 1, 2):
        torch.testing.assert_close(actual.dense(t+shift, d), expected.dense(t, d),
                                   atol=1e-12, rtol=1e-12)
