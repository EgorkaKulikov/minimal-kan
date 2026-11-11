"""Compatibility alias: this module IS ``minimal_kan.fit.lsq`` (same module object)."""
import sys

from minimal_kan.fit import lsq as _m

sys.modules[__name__] = _m
