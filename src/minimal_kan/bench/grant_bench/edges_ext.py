"""Compatibility alias: this module IS ``minimal_kan.baselines.external`` (same module object):
pykan ``KANLayer`` and efficient-kan ``KANLinear`` stacks, imported lazily (extra ``bench``)."""
import sys

from minimal_kan.baselines import external as _m

sys.modules[__name__] = _m
