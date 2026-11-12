"""The ONE place where the experiment package touches private parts of ``minimal_kan`` (AR-7).

The library has no public accessors yet for the edge bookkeeping of ``KANLayer``, the raw shape parameter of a
bounded generating function, the static-cache flag of a basis and the fused local contraction.  Suites and
``common`` call the functions below instead of ``layer._where`` / ``layer._meta`` / ``gen._lam()`` /
``basis._static`` / ``minimal_kan.baselines._local_fused``; a refactoring of those internals then breaks this
module only (and ``tests/bench_pkg/test_review_v2_suites_internals.py``), not a dozen suites silently.

Public library methods that would replace this module (requested from ``minimal_kan``):

    KANLayer.edge_slot(q, p) -> (group, row)          # replaces layer._where[(q, p)]
    KANLayer.edge_slots() -> iterable of ((q, p), (group, row))   # replaces layer._where.items()
    KANLayer.edge_basis(q, p) -> basis                # replaces layer.bases[layer._meta[g][0]]
    KANLayer.group_basis(g) -> basis
    KANLayer.group_tau(g) -> Tensor                   # replaces getattr(layer, f"_tau{g}")
    GeneratingFunction.lam() -> Tensor                # replaces gen._lam()
    MinimalSplineBasis.is_static -> bool              # replaces basis._static
    minimal_kan.baselines.local_fused                 # public re-export of baselines._local_fused.local_fused
"""
from __future__ import annotations

from typing import Any, Iterator, Tuple

from minimal_kan.baselines._local_fused import local_fused  # noqa: F401  (re-export, see docstring)

__all__ = ["edge_slot", "edge_slots", "edge_basis", "group_basis", "group_tau", "generating_lam",
           "basis_is_static", "local_fused"]


def edge_slot(layer: Any, q: int, p: int) -> Tuple[int, int]:
    """(group, row) of edge (q, p) of a ``minimal_kan.nn.KANLayer``: ``layer.params[group][row]``."""
    return layer._where[(q, p)]


def edge_slots(layer: Any) -> Iterator[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """((q, p), (group, row)) of every edge, in the layer's own order."""
    return iter(layer._where.items())


def group_basis(layer: Any, g: int) -> Any:
    return layer.bases[layer._meta[g][0]]


def edge_basis(layer: Any, q: int, p: int) -> Any:
    return group_basis(layer, edge_slot(layer, q, p)[0])


def group_tau(layer: Any, g: int) -> Any:
    """Nodes of the nodal parametrisation of group ``g``."""
    return getattr(layer, "_tau%d" % g)


def generating_lam(gen: Any) -> Any:
    """Raw (unbounded) shape parameter of a bounded generating function."""
    return gen._lam()


def basis_is_static(basis: Any) -> bool:
    """Whether the basis caches its matrices outside the autograd graph (shape not trainable)."""
    return bool(basis._static)
