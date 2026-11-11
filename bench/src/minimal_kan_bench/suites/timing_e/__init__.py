"""Timing experiments: machine-dependent measurements (wall time per epoch, time to a tolerance, build and
evaluation cost).  Implements the task type ``timing`` (formerly an interface stub).

The task (``_task``) is organised in *blocks*: a config method names a block, a block enumerates its cells,
measures one cell and reads the stored records of its former raw format.  Factor ``run`` names a stored run
(former raw file in ``task_params.runs``, read in place) or a new one.  Times are never compared by
``mkbench resample``; non-time quantities (errors, epochs, number of coefficients) are.

Ported so far: E14 (``experiments/training-time``) -- blocks ``e14-m1`` (time of one training epoch),
``e14-m2`` (time and epochs to a tolerance, approximation ceiling), ``e14-m3`` (basis build time), targets
``e14:*``, analysis kind ``e14-timing`` with the former tables tab:e14-timing / tab:e14-tolerance.
T-ML-12c (``experiments/edge-evaluation-cost``) -- blocks ``t12c-plan`` (timing plan from the stored
param-efficiency analysis) and ``t12c-time`` (per-layer cost of one plan block), targets ``t12c:*``,
analysis kind ``t12c-cost`` with the former tables tab:cost / tab:cost-cells / fig:cost caption.
kan2 EC2-t / EX2-t (``experiments/kan2-step-time``) -- blocks ``ec2t-step`` and ``ex2t-step`` (stored step-time
runs only; a re-measurement is not ported), targets ``kan2t:*``, analysis kind ``kan2-step-time`` (H-EC2a and the
time columns of the former EC2-summary.txt / EX-summary.txt).
"""
from __future__ import annotations

from ...analysis import register_analysis
from . import _task  # noqa: F401  (registers the task type 'timing')
from . import _e14_blocks  # noqa: F401  (registers the E14 blocks and targets)
from . import _t12c_blocks  # noqa: F401  (registers the T-ML-12c blocks and targets)
from . import _kan2t_blocks  # noqa: F401  (registers the EC2-t / EX2-t blocks and targets)
from . import _e14_analysis, _e14_tables, _kan2t_analysis, _t12c_analysis, _t12c_tables

register_analysis("e14-timing", _e14_analysis.analyse, _e14_tables.render)
register_analysis("t12c-cost", _t12c_analysis.analyse, _t12c_tables.render)
register_analysis("kan2-step-time", _kan2t_analysis.analyse, _kan2t_analysis.render)
