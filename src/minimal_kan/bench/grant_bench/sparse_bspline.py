"""Former sparse B-spline basis of the T-ML-12c timing control -- the single copy now lives in
``minimal_kan.baselines.bspline`` (same code; deprecated alias)."""
from minimal_kan.baselines.bspline import SparseBSplineLayer, bspline_sparse

__all__ = ["bspline_sparse", "SparseBSplineLayer"]
