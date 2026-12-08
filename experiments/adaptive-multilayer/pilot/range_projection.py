"""Range-safe training for edges with nonnegative partition-of-unity bases.

Experiment helper, not a general guarantee for arbitrary generating spaces.
The caller must establish the basis property over the entire input interval.
"""
import math

import torch


def hidden_range_bound(coefficients: torch.Tensor) -> torch.Tensor:
    """Return an absolute bound per hidden node.

    Coefficients have shape (hidden nodes, incoming edges, basis functions).
    If each edge basis is nonnegative and sums to one, the edge lies between
    its minimum and maximum coefficient. Summing bounds across incoming edges
    gives an interval containing the hidden node over the whole input box.
    """
    if coefficients.ndim != 3 or any(n == 0 for n in coefficients.shape):
        raise ValueError("expected nonempty (hidden, incoming, basis) coefficients")
    lo = coefficients.amin(dim=2).sum(dim=1)
    hi = coefficients.amax(dim=2).sum(dim=1)
    return torch.maximum(lo.abs(), hi.abs())


@torch.no_grad()
def project_hidden_range_(coefficients: torch.Tensor, limit: float = 0.99) -> torch.Tensor:
    """Scale each node's incoming coefficient vectors jointly, in place.

    Preserves feasible nodes unchanged. This is radial rescaling into a
    sufficient feasible set, not an orthogonal/Euclidean projection.
    The output coordinate interval is assumed symmetric about zero.
    """
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("limit must be finite and positive")
    if not coefficients.is_floating_point():
        raise TypeError("coefficients must be floating point")
    scale = (hidden_range_bound(coefficients) / limit).clamp_min(1.0)
    coefficients.div_(scale[:, None, None])
    return coefficients
