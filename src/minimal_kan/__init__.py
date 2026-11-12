"""minimal_kan: Kolmogorov-Arnold networks with minimal-spline edges.

Subpackages (public API, each defines ``__all__``; docs/api.md)
-----------------------------------------------------------------
basis     : generating spaces phi = (1, rho, sigma), grids, MinimalSplineBasis, admissibility checks,
            mpmath reference values.
nn        : EdgeSpec, KANLayer, KAN, KANLinear (efficient-kan signature), initialisation.
fit       : direct least squares, quasi-interpolation, exact refinement, trainable shape parameters.
baselines : competing edge bases and layers (B-spline, Chebyshev, Fourier, RBF), MLP, wrappers of
            pykan / efficient-kan.

The experiment base is the separate package ``minimal_kan_bench`` (directory ``bench/``).
"""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("minimal-kan")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "1.0.0"

from minimal_kan import baselines, basis, fit, nn  # noqa: E402  (public subpackages)

__all__ = ["basis", "nn", "fit", "baselines", "__version__"]
