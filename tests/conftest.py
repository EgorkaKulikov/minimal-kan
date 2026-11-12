"""Top-level test configuration: automatic ``reference_platform`` marker for tests that compare with golden fixtures.

The golden fixtures (``tests/library/data/golden``, ``tests/bench_pkg/data/golden``) are bit-exact records
of the former implementations, produced on the reference platform (macOS arm64, torch 2.13, see
``requirements-paper.lock.txt``). On another BLAS / libm / torch build the same computation differs in the
last bits, so a comparison with them is a regression check on the reference platform only.

A test is marked when its function -- directly, through module-level helper functions it calls, or through
the fixtures it requests -- uses a golden object: the loader modules ``mk_golden`` / ``bench_pkg._golden``
(``load``, ``nan_eq``, ...) or a module-level name bound to loaded fixture data (``A, V = load(...)``).
No test names are listed by hand.
"""
from __future__ import annotations

import dis
import inspect
import types
from pathlib import Path

import pytest

GOLDEN_MODULES = ("mk_golden", "tests.bench_pkg._golden", "bench_pkg._golden")


def _is_golden(obj) -> bool:
    if isinstance(obj, types.ModuleType):          # ``from . import _golden`` / ``import mk_golden``
        return obj.__name__ in GOLDEN_MODULES
    mod = getattr(obj, "__module__", None)
    return isinstance(mod, str) and mod in GOLDEN_MODULES


# Opcodes that load a *global* name. ``co_names`` also holds attribute names (``json.load`` puts ``load``
# there), so a name match on ``co_names`` marks tests that only call some other ``load``.
_GLOBAL_LOADS = {"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"}


def _names(code: types.CodeType) -> set[str]:
    """Global names loaded by ``code`` and the code objects nested in it (lambdas, comprehensions, closures).
    Attribute accesses (``x.load``) are not names: ``json.load`` does not match the golden ``load``; the
    golden-module form ``_golden.load`` is caught through the module object itself (see ``_is_golden``)."""
    out = {ins.argval for ins in dis.get_instructions(code) if ins.opname in _GLOBAL_LOADS}
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out |= _names(c)
    return out


_cache: dict[str, set[str]] = {}


def _fixture_values(module) -> set[int]:
    """ids of the golden data objects (``arrays``, ``values``) of every fixture of the loader(s) in ``module``."""
    out = set()
    for v in vars(module).values():
        if callable(v) and _is_golden(v) and getattr(v, "__name__", "") == "load":   # lru_cache-wrapped
            d = Path(inspect.getmodule(v).DIR)
            for js in sorted(d.glob("*.json")):
                if (d / f"{js.stem}.npz").exists():
                    out.update(id(o) for o in v(js.stem))
    return out


def _golden_names(module) -> set[str]:
    """Names in ``module`` bound to golden objects (loader functions and classes, the loaded fixture data) or
    to module-level functions that (transitively) use them."""
    key = module.__name__
    if key in _cache:
        return _cache[key]
    g = vars(module)
    data = _fixture_values(module)
    golden = {n for n, v in g.items() if _is_golden(v) or id(v) in data}
    funcs = {n: v for n, v in g.items()
             if inspect.isfunction(v) and getattr(v, "__module__", None) == module.__name__}
    used = {n: _names(inspect.unwrap(f).__code__) for n, f in funcs.items()}
    changed = True
    while changed:
        changed = False
        for n, u in used.items():
            if n not in golden and u & golden:
                golden.add(n)
                changed = True
    _cache[key] = golden
    return golden


def _func_uses(func) -> bool:
    module = inspect.getmodule(func)
    if module is None:
        return False
    return bool(_names(inspect.unwrap(func).__code__) & _golden_names(module))


def uses_golden(item) -> bool:
    func = getattr(item, "function", None)
    if func is None:
        return False
    if _func_uses(func):
        return True
    fm = item.session._fixturemanager
    for fname in getattr(item, "fixturenames", ()):
        for fdef in fm.getfixturedefs(fname, item) or ():
            f = getattr(fdef, "func", None)
            if f is not None and _func_uses(f):
                return True
    return False


def mark_golden(items) -> None:
    for item in items:
        if uses_golden(item):
            item.add_marker(pytest.mark.reference_platform)


def pytest_collection_modifyitems(config, items):
    mark_golden(items)
