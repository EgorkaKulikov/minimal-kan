"""NU-04: resonance on a nonuniform grid and in undamped ExpTrig / DampedTrig is rejected."""
import math

import pytest
import torch

from minimal_kan.basis import (DampedTrig, ExpTrig, LocalTrig, MinimalSplineBasis, Trig,
                               check_wronskian)
from minimal_kan.basis.grid import extend_nodes

DT = torch.float64
TP = 2 * math.pi


def _nodes(steps):
    return torch.cat([torch.zeros(1, dtype=DT), torch.cumsum(torch.tensor(steps, dtype=DT), 0)])


@pytest.mark.parametrize("gen", [Trig(1.0), LocalTrig(1.0)])
def test_nonuniform_resonant_steps_rejected(gen):
    x = _nodes([2.5, TP - 2.5, 2.5, TP - 2.5])        # every gamma*h < 2*pi, h_k + h_{k+1} = 2*pi
    rep = check_wronskian(gen, extend_nodes(x, 2), strict=False)
    assert rep["status"] == "error" and "chain_check" in rep
    with pytest.raises(ValueError):
        MinimalSplineBasis(x, gen)


def test_nonuniform_admissible_steps_accepted():
    x = _nodes([2.5, TP - 2.8, 2.5, TP - 2.8])
    assert MinimalSplineBasis(x, Trig(1.0)).wronskian_report["status"] == "ok"


@pytest.mark.parametrize("gen", [ExpTrig(0.0, TP), DampedTrig(0.0, TP), DampedTrig(1e-6, TP)])
def test_undamped_exptrig_resonance_rejected(gen):
    with pytest.raises(ValueError):
        MinimalSplineBasis.uniform(4, 0.0, 4.0, gen)          # beta*h = 2*pi


@pytest.mark.parametrize("gen", [ExpTrig(0.3, TP), ExpTrig(1.0, 1.4), DampedTrig(1.0, 1.4)])
def test_damped_or_small_beta_h_accepted(gen):
    MinimalSplineBasis.uniform(4, 0.0, 4.0, gen)
