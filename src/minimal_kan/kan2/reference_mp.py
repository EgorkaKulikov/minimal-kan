"""Compatibility alias: this module IS ``minimal_kan.basis.reference`` (same module object)."""
import sys

from minimal_kan.basis import reference as _m

sys.modules[__name__] = _m
