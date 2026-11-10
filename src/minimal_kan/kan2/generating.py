"""Compatibility alias: this module IS ``minimal_kan.basis.generating`` (same module object)."""
import sys

from minimal_kan.basis import generating as _m

sys.modules[__name__] = _m
