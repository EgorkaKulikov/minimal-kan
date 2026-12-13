"""KAN: a stack of ``KANLayer`` .

No normalisation between layers: the interval of layer l+1 is set by its edge specs (inputs outside
are clamped and counted, ``clip_fractions``).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from .edge_spec import EdgeSpec
from .init import InitConfig
from .layer import KANLayer, _check_generator_aliases, _generator_aliases, _GENERATOR_ALIASES

__all__ = ["KAN"]

_RESIDUAL_ALIASES = "_residual_aliases_v1"


def _per_layer(x, L: int, name: str, scalar_types):
    if isinstance(x, scalar_types) or x is None:
        return [x] * L
    x = list(x)
    if len(x) != L:
        raise ValueError(f"{name}: expected one item per layer ({L}), got {len(x)}")
    return x


def _residual_aliases(layers) -> list[int]:
    """Assign alias IDs to persistent residual tensors in layer and key order."""
    seen, aliases = {}, []
    for layer in layers:
        if layer.base_fun is not None:
            for _, tensor in sorted(layer.base_fun.state_dict(keep_vars=True).items()):
                if torch.is_tensor(tensor):
                    aliases.append(seen.setdefault(id(tensor), len(seen)))
    return aliases


def _save_residual_aliases(module, state_dict, prefix, local_metadata) -> None:
    state_dict[prefix + _RESIDUAL_ALIASES] = torch.tensor(_residual_aliases(module.layers), dtype=torch.long)


def _check_residual_aliases(module, state_dict, prefix, local_metadata, *_) -> None:
    key = prefix + _RESIDUAL_ALIASES
    # PyTorch passes assign through the load metadata of nested modules as well.
    assign = local_metadata.get("assign_to_params_buffers", False)
    if not assign and key not in state_dict:
        return
    aliases = _residual_aliases(module.layers)
    if assign and len(set(aliases)) != len(aliases):
        raise RuntimeError("KAN with shared residual parameters or persistent buffers does not support "
                           "load_state_dict(assign=True); reload the checkpoint and use assign=False "
                           "on a fresh model to preserve sharing.")
    if key not in state_dict:
        return  # Legacy checkpoints did not record residual sharing.
    saved = state_dict.pop(key)
    expected = torch.tensor(aliases, dtype=torch.long)
    if (not torch.is_tensor(saved) or saved.is_meta or expected.is_meta
            or saved.dtype != expected.dtype or not torch.equal(saved.to(expected.device), expected)):
        raise RuntimeError(f"Checkpoint residual sharing buffer {key!r} does not match the model. "
                           "Construct the model with the same shared residual modules.")


class KAN(nn.Module):
    """Stack of KAN layers with widths (N_0, ..., N_L).

    Args:
      widths       : layer widths, at least two entries.
      edges        : EdgeSpec for all layers, or a sequence of L items (each passed to its layer as
                     ``edges``: EdgeSpec, list of n_in specs or an n_out x n_in matrix).
      base, base_clamp, base_init, init : as in ``KANLayer`` (``base`` may be given per layer).
      share_basis  : layers whose edges have the same generating object and nodes share one basis
                     object (clamp statistics are then aggregated, key 'shared' in clip_fractions).
    """

    def __init__(self, widths: Sequence[int], edges, *, base=None, base_clamp: bool = True,
                 base_init: str = "xavier", init: Optional[InitConfig] = None,
                 share_basis: bool = False):
        super().__init__()
        widths = [int(w) for w in widths]
        if len(widths) < 2 or any(w < 1 for w in widths):
            raise ValueError(f"widths: at least two entries >= 1, got {widths}")
        L = len(widths) - 1
        E = _per_layer(edges, L, "edges", EdgeSpec)
        Bs = _per_layer(base, L, "base", (str, bool, nn.Module))
        self.widths, self.share_basis = widths, bool(share_basis)
        cache: Optional[Dict] = {} if self.share_basis else None
        self.layers = nn.ModuleList(
            KANLayer(widths[i], widths[i + 1], E[i], base=Bs[i], base_clamp=base_clamp,
                     base_init=base_init, init=init, basis_cache=cache)
            for i in range(L))
        bases = (basis for layer in self.layers for basis in layer.bases)
        self.register_buffer(_GENERATOR_ALIASES, _generator_aliases(bases))
        self.register_load_state_dict_pre_hook(_check_generator_aliases)
        self.register_state_dict_post_hook(_save_residual_aliases)
        self.register_load_state_dict_pre_hook(_check_residual_aliases)

    @property
    def depth(self) -> int:
        return len(self.layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        for layer in self.layers:
            layer.reset_parameters(generator)

    def n_trainable(self) -> int:
        return sum(P.numel() for P in self.parameters() if P.requires_grad)

    def n_spline_coefficients(self) -> int:
        return sum(layer.n_spline_coefficients() for layer in self.layers)

    def clip_fractions(self) -> Dict[str, float]:
        """{'shared': f} when one basis object serves all layers, else {'layer<i>': f}."""
        ids = {id(B) for layer in self.layers for B in layer.bases}
        if self.share_basis and len(ids) == 1 and len(self.layers) > 1:
            return {"shared": self.layers[0].clip_fraction()}
        return {f"layer{i}": layer.clip_fraction() for i, layer in enumerate(self.layers)}

    def reset_clip_stats(self) -> None:
        for layer in self.layers:
            layer.reset_clip_stats()

    def layer_edge_functions(self, layer: int, t: Tensor, *, include_base: bool = True) -> Tensor:
        return self.layers[layer].edge_functions(t, include_base=include_base)

    def extra_repr(self) -> str:
        return f"widths={self.widths}, L={self.depth}, params={self.n_trainable()}"
