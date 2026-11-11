"""Former helpers of kan2.layers (kept for imports): contract and silu_d are those of
``minimal_kan.nn._ops``; the inspection methods of the former mixin are methods of
``minimal_kan.nn.KANLayer`` now (docs/migration/nn.md).
"""
from minimal_kan.nn._ops import contract, silu_d

__all__ = ["contract", "silu_d", "LayerInspectMixin"]


class LayerInspectMixin:
    """Former mixin of KANLayer2; its methods live in ``minimal_kan.nn.KANLayer``."""
