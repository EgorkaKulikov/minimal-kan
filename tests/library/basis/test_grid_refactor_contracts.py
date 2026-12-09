"""Grid contracts: endpoints, local refinement, reproducibility and validation."""
import math

import pytest
import torch

from minimal_kan.basis import MinimalSplineBasis, Poly, grid

DT = torch.float64
A, B, N = -2.3, 1.7, 12


def _check(x):
    assert x.dtype == DT and x.shape == (N + 1,)
    assert x[0].item() == A and x[-1].item() == B
    assert torch.all(x.diff() > 0)


def test_uniform_grid_and_external_knots():
    x = grid.uniform(N, A, B)
    _check(x)
    torch.testing.assert_close(x.diff(), torch.full((N,), (B - A) / N, dtype=DT))
    nonuniform = torch.tensor([-1.0, -0.7, 0.4, 1.2], dtype=DT)
    ext = grid.extend_nodes(nonuniform, n_ext=2)
    expected = torch.tensor([-1.6, -1.3, -1.0, -0.7, 0.4, 1.2, 2.0, 2.8], dtype=DT)
    torch.testing.assert_close(ext, expected, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(grid.extend_nodes(nonuniform, n_ext=0), nonuniform)


@pytest.mark.parametrize("eps", [0.003, 1.0])
def test_shishkin_one_sided_transition_and_reflection(eps):
    left = grid.shishkin_left(N, eps, a=A, b=B)
    right = grid.shishkin_right(N, eps, a=A, b=B)
    _check(left)
    _check(right)
    sigma = min(0.5, 3 * eps * math.log(N))
    assert right[N // 2].item() == pytest.approx(B - (B - A) * sigma, abs=1e-14)
    torch.testing.assert_close(left, A + B - right.flip(0), atol=1e-14, rtol=1e-14)
    for actual, h in ((right.diff()[:N // 2], 2 * (B - A) * (1 - sigma) / N),
                      (right.diff()[N // 2:], 2 * (B - A) * sigma / N)):
        torch.testing.assert_close(actual, torch.full_like(actual, h), atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize("eps", [0.003, 1.0])
def test_shishkin_two_sided_transition_and_symmetry(eps):
    x = grid.shishkin_both(N, eps, a=A, b=B)
    _check(x)
    sigma = min(0.25, 3 * eps * math.log(N))
    q = N // 4
    assert x[q].item() == pytest.approx(A + (B - A) * sigma, abs=1e-14)
    assert x[3 * q].item() == pytest.approx(B - (B - A) * sigma, abs=1e-14)
    torch.testing.assert_close(x, A + B - x.flip(0), atol=1e-14, rtol=1e-14)
    for actual, h in ((x.diff()[:q], 4 * (B - A) * sigma / N),
                      (x.diff()[q:3 * q], 2 * (B - A) * (1 - 2 * sigma) / N),
                      (x.diff()[3 * q:], 4 * (B - A) * sigma / N)):
        torch.testing.assert_close(actual, torch.full_like(actual, h), atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize("side,ratio", [("right", 0.7), ("left", 1 / 0.7)])
def test_geometric_step_ratios(side, ratio):
    x = grid.geometric(N, 0.7, side=side, a=A, b=B)
    _check(x)
    steps = x.diff()
    torch.testing.assert_close(steps[1:] / steps[:-1], torch.full((N - 1,), ratio, dtype=DT),
                               atol=1e-12, rtol=1e-12)


def test_random_grid_is_local_rng_and_step_ratio_bounded():
    before = torch.random.get_rng_state().clone()
    x = grid.random_perturbed(N, 41, mu=1.8, a=A, b=B)
    same = grid.random_perturbed(N, 41, mu=1.8, a=A, b=B)
    different = grid.random_perturbed(N, 42, mu=1.8, a=A, b=B)
    _check(x)
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.equal(x, same) and not torch.equal(x, different)
    h = x.diff()
    assert h.max() / h.min() <= 1.8 + 1e-12


@pytest.mark.parametrize("make", [lambda: grid.shishkin_right(5, 0.1),
                                  lambda: grid.shishkin_left(5, 0.1),
                                  lambda: grid.shishkin_both(6, 0.1),
                                  lambda: grid.geometric(8, 1.0),
                                  lambda: grid.geometric(8, 0.0),
                                  lambda: grid.geometric(8, 0.5, side="middle")])
def test_invalid_grid_options_are_rejected(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize("nodes", [torch.tensor([0., 1., 2.], dtype=torch.float32),
                                   torch.tensor([0., 1.], dtype=DT),
                                   torch.tensor([0., 1., 1.], dtype=DT),
                                   torch.tensor([0., 2., 1.], dtype=DT),
                                   torch.tensor([[0., 1., 2.]], dtype=DT)])
def test_basis_rejects_invalid_nodes(nodes):
    with pytest.raises(ValueError):
        MinimalSplineBasis(nodes, Poly())
