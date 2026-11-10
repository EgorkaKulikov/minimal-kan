"""minimal_kan.basis: the single implementation of quadratic minimal-spline bases.

    generating  -- generating spaces phi = (1, rho, sigma): Poly, Trig, LocalTrig, Hyp, LocalHyp,
                   ExpPair, ExpRates, TExp, ExpTrig, DampedTrig, Custom
    grid        -- node generators (uniform, Shishkin, geometric, random), extend_nodes
    spline      -- MinimalSplineBasis(nodes, generating): sparse (idx, vals), dense, eval_on
    checks      -- admissibility: Wronskian, degenerate steps (Trig gamma*h near 2*pi*m)
    reference   -- mpmath reference values (test oracle)

``minimal_kan.kan2`` re-exports these names; ``minimal_kan.core`` keeps its own BasisConfig-based
implementation for now (docs/architecture-migration.md).
"""
from . import grid, reference
from .checks import check_wronskian, wronskian_values
from .generating import (Custom, DampedTrig, ExpPair, ExpRates, ExpTrig, GeneratingFunction, Hyp,
                         LocalHyp, LocalTrig, Poly, TExp, Trig, local_frame_phi)
from .spline import MinimalSplineBasis, to_dense

__all__ = [
    "GeneratingFunction", "Poly", "Trig", "LocalTrig", "Hyp", "LocalHyp", "ExpPair", "ExpRates",
    "TExp", "ExpTrig", "DampedTrig", "Custom", "local_frame_phi",
    "MinimalSplineBasis", "to_dense", "check_wronskian", "wronskian_values", "grid", "reference",
]
