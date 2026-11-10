"""Compatibility alias: this module IS ``minimal_kan.basis.checks`` (same module object)."""
import sys

from minimal_kan.basis import checks as _m

sys.modules[__name__] = _m
