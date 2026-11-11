"""EdgeSpec and edge-grid normalisation for kan2.layers.

Basis group key = (id(generating), nodes): edges with this key share one MinimalSplineBasis
(evaluated once per input column). Parameter group key = basis key + (param, qi_kind):
one trainable tensor per group, one shared Lambda buffer for 'nodal'.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from minimal_kan.basis.generating import GeneratingFunction
from minimal_kan.basis.grid import uniform
from minimal_kan.fit.qi import KINDS

__all__ = ["EdgeSpec", "PARAMS", "edge_grid", "group_edges"]

PARAMS = ("coef", "nodal")


@dataclass(eq=False)
class EdgeSpec:
    """Edge function f in S(phi, nodes), nodes = x_0 < ... < x_n with x_0 = a, x_n = b
    (outer nodes are built by MinimalSplineBasis); nodes=None -> grids.uniform(n, a, b).
    param 'coef': trainable c (N = n+2); 'nodal': trainable v = f(tau) (M points of
    qi_kind), c = Lambda v."""
    generating: GeneratingFunction
    nodes: Optional[Tensor] = None
    param: str = "coef"
    qi_kind: str = "theta"
    n: int = 8
    a: float = -1.0
    b: float = 1.0
    check: bool = True

    def __post_init__(self):
        if self.param not in PARAMS:
            raise ValueError(f"param must be one of {PARAMS}")
        if self.qi_kind not in KINDS:
            raise ValueError(f"qi_kind must be one of {KINDS}")
        if self.nodes is None:
            self.nodes = uniform(self.n, self.a, self.b)
        self.nodes = torch.as_tensor(self.nodes, dtype=torch.float64).detach().clone()
        self.n = int(self.nodes.numel()) - 1
        self.a, self.b = float(self.nodes[0]), float(self.nodes[-1])

    def basis_key(self) -> Tuple:
        return (id(self.generating), tuple(self.nodes.tolist()))

    def group_key(self) -> Tuple:
        return self.basis_key() + (self.param,
                                   self.qi_kind if self.param == "nodal" else None)


def edge_grid(edges, n_in: int, n_out: int) -> List[List[EdgeSpec]]:
    """EdgeSpec | list of n_in (by inputs) | n_out x n_in matrix -> grid[q][p]."""
    if isinstance(edges, EdgeSpec):
        return [[edges] * n_in for _ in range(n_out)]
    edges = list(edges)
    if edges and all(isinstance(e, EdgeSpec) for e in edges):
        if len(edges) != n_in:
            raise ValueError("per-input edges: length must be n_in")
        return [list(edges) for _ in range(n_out)]
    if len(edges) != n_out or any(len(r) != n_in for r in edges):
        raise ValueError("edges must be EdgeSpec, list of n_in, or n_out x n_in matrix")
    if not all(isinstance(e, EdgeSpec) for r in edges for e in r):
        raise TypeError("edges matrix must contain EdgeSpec objects")
    return [list(r) for r in edges]


def group_edges(grid: List[List[EdgeSpec]]) -> Tuple[Dict, Dict]:
    """bases: basis_key -> (spec, [p]); groups: group_key -> (spec, [(q, p)]).
    Traversal p outer, q inner; dict insertion order fixes group numbering."""
    bases: Dict = {}
    groups: Dict = {}
    n_out, n_in = len(grid), len(grid[0])
    for p in range(n_in):
        for q in range(n_out):
            s = grid[q][p]
            inp = bases.setdefault(s.basis_key(), (s, []))[1]
            if not inp or inp[-1] != p:
                inp.append(p)
            groups.setdefault(s.group_key(), (s, []))[1].append((q, p))
    return bases, groups
