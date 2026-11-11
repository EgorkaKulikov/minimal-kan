"""Compatibility alias: this module IS ``minimal_kan.nn.edge_spec`` (same module object)."""
import sys

from minimal_kan.nn import edge_spec as _m

sys.modules[__name__] = _m
