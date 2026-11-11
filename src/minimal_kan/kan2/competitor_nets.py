"""Former kan2 competitor nets -- thin wrappers over ``minimal_kan.baselines`` (deprecated).

``BasisKANLayer`` is ``baselines.EdgeKANLayer`` with the former per-input initialisation; its
coefficients are one tensor ``coef`` (n_out, n_in, n_basis), ``coeffs[p]`` is the view
``coef[:, p, :]`` (docs/migration/baselines.md). ``MLP`` keeps the former default act='tanh'.
"""
from __future__ import annotations

from typing import List

from minimal_kan.baselines import layers as _layers
from minimal_kan.baselines import mlp as _mlp
from minimal_kan.baselines.mlp import mlp_param_count, mlp_width_for_budget

__all__ = ["BasisKANLayer", "MLP", "mlp_param_count", "mlp_width_for_budget"]


class BasisKANLayer(_layers.EdgeKANLayer):
    """y_q = sum_p sum_k c_{q,p,k} b^{(p)}_k(z_p); trainable c.

    basis_per_input: one basis object (shared by all inputs) or a list of n_in objects with the
    contract n_basis / eval(t, deriv).
    """

    def __init__(self, n_in: int, n_out: int, basis_per_input,
                 init_scale: float = 0.1, seed: int = 0):
        super().__init__(n_in, n_out, basis_per_input, init="randn_per_input",
                         init_std=init_scale, seed=seed)

    @property
    def coeffs(self):
        """Former per-input coefficient list: coeffs[p] = coef[:, p, :] (views)."""
        return [self.coef[:, p, :] for p in range(self.n_in)]


class MLP(_mlp.MLP):
    """Fully connected net widths = [n_in, w_1, ..., w_D, n_out], float64."""

    def __init__(self, widths: List[int], act: str = "tanh"):
        super().__init__(widths, act)
