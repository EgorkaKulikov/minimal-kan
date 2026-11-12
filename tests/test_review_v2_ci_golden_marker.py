"""Self-check of the automatic ``reference_platform`` marker (tests/conftest.py, review v2 TS-3).

The marker must follow the golden loader, not a homonymous attribute: ``json.load(...)`` in a test of a
module that also imports ``from ._golden import load`` is not a use of the golden fixtures.
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

ROOT_CONFTEST = Path(__file__).resolve().parent / "conftest.py"


def _conftest():
    spec = importlib.util.spec_from_file_location("_mk_root_conftest_probe", ROOT_CONFTEST)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._fixture_values = lambda module: set()      # the probe loader has no fixture files
    return mod


def _probe_module(cf, src: str):
    """A synthetic test module whose ``load`` is a golden loader (``__module__`` = ``mk_golden``)."""
    gold = types.ModuleType("mk_golden")

    def load(name):                       # stand-in for the golden loader
        return None

    load.__module__ = "mk_golden"
    gold.load = load
    mod = types.ModuleType("_mk_probe_tests")
    mod.__dict__.update({"json": json, "load": load, "_golden": gold})
    exec(compile(src, "<probe>", "exec"), mod.__dict__)
    for v in vars(mod).values():
        if isinstance(v, types.FunctionType) and v is not load:
            v.__module__ = mod.__name__
    sys.modules[mod.__name__] = mod
    cf._cache.pop(mod.__name__, None)
    return mod


def test_attribute_named_load_is_not_golden():
    cf = _conftest()
    m = _probe_module(cf, "def test_plain_json(p):\n    return json.load(p)\n")
    assert not cf._func_uses(m.test_plain_json)


def test_golden_load_is_detected_directly_nested_and_through_module():
    cf = _conftest()
    src = ("def test_direct():\n    return load('x')\n"
           "def test_lambda():\n    return (lambda: load('x'))()\n"
           "def _helper():\n    return load('x')\n"
           "def test_helper():\n    return _helper()\n"
           "def test_module_attr():\n    return _golden.load('x')\n")
    m = _probe_module(cf, src)
    for name in ("test_direct", "test_lambda", "test_helper", "test_module_attr"):
        assert cf._func_uses(getattr(m, name)), name
