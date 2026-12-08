"""Deterministic regression tests for the hidden range fix.

Run: PYTHONPATH=/path/to/minimal-kan/src python test_range_projection.py
"""
import unittest
from itertools import product

import torch
from minimal_kan.basis import LocalHyp, LocalTrig, MinimalSplineBasis, Poly
from minimal_kan.nn import EdgeSpec, KANLayer

from range_projection import hidden_range_bound, project_hidden_range_


class RangeProjectionTests(unittest.TestCase):
    def setUp(self):
        self.previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)

    def tearDown(self):
        torch.set_default_dtype(self.previous_dtype)

    def test_feasible_node_is_unchanged_and_projection_is_in_place(self):
        h = torch.tensor([[[0.1, -0.2], [0.3, 0.4]],
                          [[-3.0, -2.0], [1.0, 0.0]]], requires_grad=True)
        original = h.detach().clone()
        self.assertIs(project_hidden_range_(h), h)
        torch.testing.assert_close(h[0], original[0], rtol=0, atol=0)
        torch.testing.assert_close(h[1], original[1] * (0.99 / 3.0))
        self.assertLessEqual(float(hidden_range_bound(h).max().detach()), .99 + 1e-14)
        after = h.detach().clone()
        project_hidden_range_(h)
        torch.testing.assert_close(h, after, rtol=0, atol=1e-14)

    def test_mixed_spline_layer_no_clipping_after_projection(self):
        # Deliberately large positive/negative coefficients force the old
        # implementation outside the working interval, including at its ends.
        gens = [Poly(), LocalTrig(2.0), LocalTrig(4.0), LocalHyp(1.0), LocalHyp(3.0)]
        nodes = torch.linspace(-1.0, 1.0, 65)
        x = torch.cartesian_prod(nodes, nodes)
        coeff = torch.stack([torch.linspace(1.2, 2.5, 12), torch.linspace(0.8, 1.7, 12),
                             torch.linspace(-2.6, -1.1, 12), torch.linspace(-1.8, -0.6, 12)]).view(2, 2, 12)
        # Check every pair of admissible input-edge spaces, using actual library bases.
        grids = [MinimalSplineBasis.uniform(10, -1., 1., g).dense(nodes) for g in gens]
        for weights in grids:
            self.assertGreaterEqual(float(weights.min()), -1e-12)
            torch.testing.assert_close(weights.sum(1), torch.ones(len(nodes)), atol=1e-12, rtol=0)
        projected = coeff.clone()
        project_hidden_range_(projected)
        for i, j in product(range(len(gens)), repeat=2):
            unbounded = (grids[i] @ coeff[0, 0])[:, None] + (grids[j] @ coeff[0, 1])[None, :]
            self.assertTrue(bool((unbounded.abs() > 1).any()))
            for q in range(2):
                z = (grids[i] @ projected[q, 0])[:, None] + (grids[j] @ projected[q, 1])[None, :]
                self.assertLessEqual(float(z.abs().max()), .99 + 1e-12)
        # Verify the real KANLayer, not just design-matrix arithmetic.
        layer = KANLayer(2, 2, [[EdgeSpec(gens[0], n=10), EdgeSpec(gens[2], n=10)],
                                [EdgeSpec(gens[3], n=10), EdgeSpec(gens[4], n=10)]], base=None)
        with torch.no_grad():
            for q, p in product(range(2), repeat=2):
                g, j = layer.edge_slot(q, p)
                layer.params[g][j].copy_(projected[q, p])
            z = layer(x)
        self.assertLessEqual(float(z.abs().max()), .99 + 1e-12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            project_hidden_range_(torch.zeros(2, 12))
        with self.assertRaises(ValueError):
            project_hidden_range_(torch.zeros(2, 2, 12), limit=0)


if __name__ == '__main__':
    unittest.main()
