"""Layer experiments E12 / E13 / E15: networks whose edges (or layers) carry different generating spaces.

Ported so far: E13 (``experiments/direct-vs-gradient``), direct least squares versus gradient training of one
layer (task ``direct-vs-grad``, modules ``_e13*``, analysis kind ``direct-vs-grad``); E12 (``experiments/heterogeneous-edges``), heterogeneous generating spaces on the edges of one
layer -- direct least squares for a one-layer network d -> 1 (``minimal_kan.nn.KANLayer`` with one
``minimal_kan.nn.EdgeSpec`` per input), controls, choice of the spaces from data, a depth pilot with
training (``minimal_kan.nn.KAN``), and the revision blocks (extension in n, reproduction residual, dense
scan of uniform spaces, spread).

Task ``layer-lsq`` (``_task``): one cell per unit of a block, methods ``he-<block>``; stored records of the
former format are read in place (``task_params.legacy_raw``).  Targets ``he:<name>`` (``_targets``); analysis
kind ``hetero-edges`` (``analysis``) with the tables of the former paper (``tables``).
"""
from __future__ import annotations

from ...analysis import register_analysis
from ...registry import REGISTRY
from . import _task  # noqa: F401  (registers the task layer-lsq and its methods)
from . import analysis as _analysis
from . import tables as _tables
from ._targets import make_targets

for _name, _t in make_targets().items():
    REGISTRY.add("target", f"he:{_name}", _t, doc=f"[layers_e] additive target {_name} on [-1, 1]^{_t.d}: {_t.note}")

register_analysis("hetero-edges", _analysis.analyse, _tables.render)

# E13 (experiments/direct-vs-gradient): direct least squares vs gradient training of one layer.
from . import _e13_task  # noqa: E402,F401  (registers the task direct-vs-grad, its methods and targets e13:*)
from . import _e13_analysis, _e13_tables  # noqa: E402

register_analysis("direct-vs-grad", _e13_analysis.analyse, _e13_tables.render)
