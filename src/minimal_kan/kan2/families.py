"""Compatibility alias: this module IS ``minimal_kan.basis._families`` (same module object)."""
import sys

from minimal_kan.basis import _families as _m

sys.modules[__name__] = _m
