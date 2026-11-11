"""Compatibility alias: this module IS ``minimal_kan.baselines._local_fused`` (same module object)."""
import sys

from minimal_kan.baselines import _local_fused as _m

sys.modules[__name__] = _m
