"""Experiments with training of one edge or small KANs: E4, later E8 and E14.

Ported so far: E4 (``experiments/shape-tolerance``): task ``shape-tolerance`` (``_e4_task``), targets ``e347:<name>``
(``_e4_targets``: the 1-D targets of the E3 / E4 / E4b / E7 block, normalised to sup = 1 on 201 points), analysis
kind ``shape-tolerance`` (``e4_analysis``) and tables tab:e4-* (``e4_tables``).  Training uses
``minimal_kan_bench.training.train`` (no own loop); an E8 / E14 port adds its modules next to these.
"""
from __future__ import annotations

from ...analysis import register_analysis
from ...registry import REGISTRY
from . import _e4_task  # noqa: F401  (registers the task shape-tolerance and the method e4-edge)
from . import e4_analysis as _e4_analysis
from . import e4_tables as _e4_tables
from ._e4_targets import make_targets as _e4_targets

for _name, _t in _e4_targets().items():
    REGISTRY.add("target", _name, _t, doc=f"[training_e, E4] {_t.formula} on [0, 1], sup = 1 on 201 points")

register_analysis("shape-tolerance", _e4_analysis.analyse, _e4_tables.render)
