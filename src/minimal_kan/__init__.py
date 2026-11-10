"""minimal_kan: Kolmogorov-Arnold networks with quadratic minimal-spline edges.

Subpackages
-----------
core  : minimal-spline basis, KAN layer and model, least squares, training (year 1).
bench : baselines and benches of the ML paper (B-spline KAN, calendar KAN, grant_bench).
kan2  : minimal splines with an arbitrary generating function (year 2).

Public API: ``minimal_kan.core`` and ``minimal_kan.kan2`` (both define ``__all__``; docs/api.md).
``minimal_kan.bench`` is the test bench of the ML paper, not a public API.
"""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("minimal-kan")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "1.0.0"

from minimal_kan import core, kan2  # noqa: E402  (public subpackages)

__all__ = ["core", "kan2", "__version__"]
