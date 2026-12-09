"""Relative errors may flatten compatible vectors, never broadcast samples."""
import numpy as np
import pytest

from minimal_kan.fit import rel_l2, rel_linf


@pytest.mark.parametrize('metric', [rel_l2, rel_linf])
@pytest.mark.parametrize('a,b', [([1., 2., 3.], [2.]), ([2.], [1., 2., 3.]), ([], [])])
def test_relative_error_requires_equal_nonempty_sample_count(metric, a, b):
    with pytest.raises(ValueError, match='equal nonempty'):
        metric(a, b)


@pytest.mark.parametrize('metric', [rel_l2, rel_linf])
def test_relative_error_preserves_vector_column_alignment(metric):
    x = np.array([1., 2., 3.])
    assert metric(x, x[:, None]) == (0., False)
