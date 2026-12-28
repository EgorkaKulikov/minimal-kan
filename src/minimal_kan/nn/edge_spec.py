"""Edge specifications of a KAN layer (one generating space and grid per edge).

An edge function f lives in S(phi, nodes), nodes = x_0 < ... < x_n with x_0 = a, x_n = b (the outer
nodes are added by ``minimal_kan.basis.MinimalSplineBasis``); ``nodes=None`` means the uniform grid with
``n`` intervals on [a, b].

Grouping: edges with the same basis key (the same generating *object* and the same nodes) share one
``MinimalSplineBasis``, evaluated once per input column; edges with the same group key (basis key +
parametrisation) share one trainable tensor and, for ``param='nodal'``, one Lambda buffer.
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
    """Edge function f in S(phi, nodes).

    param 'coef' : trainable coefficients c (N = n + order per edge);
    param 'nodal': trainable values v = f(tau) at the points of the quasi-interpolant ``qi_kind``,
                   c = Lambda v (Lambda is rebuilt when a trainable shape parameter changes and is
                   differentiated in the shape parameter by autograd).
    check        : run the admissibility checks of the basis (Wronskian, degenerate steps).
    """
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
            raise ValueError(f"param must be one of {PARAMS}, got {self.param!r}")
        if self.qi_kind not in KINDS:
            raise ValueError(f"qi_kind must be one of {KINDS}, got {self.qi_kind!r}")
        if self.nodes is None:
            self.nodes = uniform(int(self.n), float(self.a), float(self.b))
        self.nodes = torch.as_tensor(self.nodes, dtype=torch.float64).detach().clone()
        self.n = int(self.nodes.numel()) - 1
        self.a, self.b = float(self.nodes[0]), float(self.nodes[-1])

    @property
    def n_basis(self) -> int:
        return self.n + self.generating.order

    def basis_key(self) -> Tuple:
        return (id(self.generating), tuple(self.nodes.tolist()))

    def group_key(self) -> Tuple:
        return self.basis_key() + (self.param, self.qi_kind if self.param == "nodal" else None)


def edge_grid(edges, n_in: int, n_out: int) -> List[List[EdgeSpec]]:
    """EdgeSpec | list of n_in specs (one per input) | n_out x n_in matrix -> grid[q][p]."""
    if isinstance(edges, EdgeSpec):
        return [[edges] * n_in for _ in range(n_out)]
    edges = list(edges)
    if edges and all(isinstance(e, EdgeSpec) for e in edges):
        if len(edges) != n_in:
            raise ValueError(f"per-input edges: expected {n_in} specs, got {len(edges)}")
        return [list(edges) for _ in range(n_out)]
    if len(edges) != n_out or any(len(r) != n_in for r in edges):
        raise ValueError("edges must be an EdgeSpec, a list of n_in specs or an n_out x n_in matrix")
    if not all(isinstance(e, EdgeSpec) for r in edges for e in r):
        raise TypeError("the edges matrix must contain EdgeSpec objects")
    return [list(r) for r in edges]


def group_edges(grid: List[List[EdgeSpec]]) -> Tuple[Dict, Dict]:
    """bases: basis_key -> (spec, [p]); groups: group_key -> (spec, [(q, p)]).

    Traversal is p outer, q inner; dict insertion order fixes the numbering of bases and groups.
    """
    bases: Dict = {}
    groups: Dict = {}
    n_out, n_in = len(grid), len(grid[0])
    for p in range(n_in):
        for q in range(n_out):
            s = grid[q][p]
            key = s.basis_key()
            representative, inp = bases.setdefault(key, (s, []))
            if s.check and not representative.check:
                bases[key] = (s, inp)
            if not inp or inp[-1] != p:
                inp.append(p)
            groups.setdefault(s.group_key(), (s, []))[1].append((q, p))
    return bases, groups
