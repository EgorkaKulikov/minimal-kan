"""Regression tests for representable and unrepresentable clustered grids."""
import math

import pytest
import torch

from minimal_kan.basis import grid

DT = torch.float64


@pytest.mark.parametrize("side,a,b", [("left", 0., 1.), ("right", -1., 0.)])
def test_geometric_retains_tiny_representable_steps(side, a, b):
    n, q = 64, 0.5
    x = grid.geometric(n, q, side=side, a=a, b=b)
    # Independent analytic step formula, in increasing order from zero.
    expected = torch.tensor([(1 - q) * q ** (n - 1 - i) / (1 - q ** n)
                             for i in range(n)], dtype=DT)
    if side == "right":
        expected = expected.flip(0)
    assert x[0] == a and x[-1] == b and x.numel() == n + 1
    assert torch.all(x.diff() > 0)
    torch.testing.assert_close(x.diff(), expected, atol=0, rtol=2e-13)


@pytest.mark.parametrize("side", ["left", "right"])
def test_geometric_nearly_uniform_grid_is_accurate(side):
    n, q = 17, 1 - 2**-40
    x = grid.geometric(n, q, side=side)
    powers = torch.tensor([q**i for i in range(n)], dtype=DT)
    expected = powers / powers.sum()
    if side == "left":
        expected = expected.flip(0)
    torch.testing.assert_close(x.diff(), expected, atol=0, rtol=5e-14)


@pytest.mark.parametrize("side", ["left", "right"])
def test_shishkin_retains_extremely_thin_layer(side):
    n, eps = 16, 1e-18
    x = (grid.shishkin_left(n, eps) if side == "left"
         else -grid.shishkin_right(n, eps, a=-1, b=0).flip(0))
    sigma = 3 * eps * math.log(n)
    assert x[0] == 0 and x[-1] == 1
    assert torch.all(x.diff() > 0)
    torch.testing.assert_close(x[:n//2 + 1], torch.linspace(0, sigma, n//2 + 1, dtype=DT),
                               atol=0, rtol=1e-14)


@pytest.mark.parametrize("make", [
    lambda: grid.geometric(64, .5, side="right"),
    lambda: grid.geometric(64, .5, side="left", a=1, b=2),
    lambda: grid.shishkin_right(16, 1e-18),
    lambda: grid.shishkin_both(16, 1e-18),
    lambda: grid.uniform(4, a=1, b=math.nextafter(1, 2)),
])
def test_unrepresentable_grid_fails_instead_of_returning_duplicate_knots(make):
    with pytest.raises(ValueError, match="strictly increasing"):
        make()
