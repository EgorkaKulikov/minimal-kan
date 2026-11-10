"""Compatibility alias: this module IS ``minimal_kan.basis.grid`` (same module object)."""
import sys

from minimal_kan.basis import grid as _m

sys.modules[__name__] = _m
