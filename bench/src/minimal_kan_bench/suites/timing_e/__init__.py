"""Timing experiments: machine-dependent measurements (wall time per epoch, time to a tolerance, build and
evaluation cost).  Implements the task type ``timing`` (formerly an interface stub).

The task (``_task``) is organised in *blocks*: a config method names a block, a block enumerates its cells,
measures one cell and reads the stored records of its former raw format.  Factor ``run`` names a stored run
(former raw file in ``task_params.runs``, read in place) or a new one.  Times are never compared by
``mkbench resample``; non-time quantities (errors, epochs, number of coefficients) are.

Ported so far: E14 (``experiments/training-time``) -- blocks ``e14-m1`` (time of one training epoch),
``e14-m2`` (time and epochs to a tolerance, approximation ceiling), ``e14-m3`` (basis build time), targets
``e14:*``, analysis kind ``e14-timing`` with the former tables tab:e14-timing / tab:e14-tolerance.
Planned: T-ML-12c (edge evaluation cost at a given accuracy) as further blocks of the same task.
"""
from __future__ import annotations

from ...analysis import register_analysis
from . import _task  # noqa: F401  (registers the task type 'timing')
from . import _e14_blocks  # noqa: F401  (registers the E14 blocks and targets)
from . import _e14_analysis, _e14_tables

register_analysis("e14-timing", _e14_analysis.analyse, _e14_tables.render)
