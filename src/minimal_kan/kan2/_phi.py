"""Compatibility alias: this module IS ``minimal_kan.basis._phi`` (same module object)."""
import sys

from minimal_kan.basis import _phi as _m

sys.modules[__name__] = _m
