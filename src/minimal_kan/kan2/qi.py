"""Compatibility alias: this module IS ``minimal_kan.fit.qi`` (same module object)."""
import sys

from minimal_kan.fit import qi as _m

sys.modules[__name__] = _m
