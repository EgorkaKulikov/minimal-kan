"""Nested-grid validation must not confuse distinct clustered knots."""
import pytest
import torch

from minimal_kan.basis import MinimalSplineBasis, Poly
from minimal_kan.fit import is_nested, refine

DT = torch.float64


@pytest.mark.parametrize("old,new", [
    ([0., 4e-14, 1e-13], [0., 5e-14, 1e-13]),
    ([0., 1e-14, .5, 1.], [0., .25, .5, 1.]),
    ([0., .5, 1.-1e-14, 1.], [0., .25, .5, 1.]),
])
def test_distinct_old_knots_require_distinct_matching_new_knots(old, new):
    old, new = (torch.tensor(v, dtype=DT) for v in (old, new))
    assert not is_nested(old, new)
    # Even a zero spline must reject non-nested grids before fitting.
    basis = MinimalSplineBasis(old, Poly())
    with pytest.raises(ValueError, match="not nested"):
        refine(basis, torch.zeros(basis.n_basis, dtype=DT), new)


@pytest.mark.parametrize("old", [[0., 4e-14, 1e-13], [0., 1e-14, .5, 1.]])
def test_true_clustered_refinement_remains_nested(old):
    old = torch.tensor(old, dtype=DT)
    new = torch.cat([old, old[:-1]+.5*old.diff()]).sort().values
    assert is_nested(old, new)
