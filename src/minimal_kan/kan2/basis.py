"""Compatibility alias: this module IS ``minimal_kan.basis.spline`` (same module object)."""
import sys

from minimal_kan.basis import spline as _m

sys.modules[__name__] = _m
