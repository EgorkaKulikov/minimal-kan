"""Registries by string name: tasks, methods, targets, metrics.

Everything an experiment config refers to by name is registered here with a decorator::

    @register("method", "minimal-kan", doc="KAN on minimal splines (minimal_kan.nn.KAN)")
    def _minimal_kan(widths, *, family="B", n=8, **shape): ...

Method factories have the signature ``factory(widths, **params) -> torch.nn.Module``; the module
must accept inputs of shape (N, widths[0]) and return (N, widths[-1]) or (N,).  Targets are
objects with ``d`` (input dimension) and ``__call__(x) -> (N,)``.  Metrics are
``metric(model, data) -> float``.  Tasks are classes (see ``tasks.base.Task``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

__all__ = ["KINDS", "Entry", "Registry", "REGISTRY", "register", "get", "names", "describe"]

KINDS = ("task", "method", "target", "metric")


@dataclass
class Entry:
    kind: str
    name: str
    obj: Any
    doc: str = ""
    aliases: List[str] = field(default_factory=list)


class Registry:
    def __init__(self) -> None:
        self._items: Dict[str, Dict[str, Entry]] = {k: {} for k in KINDS}
        self._alias: Dict[str, Dict[str, str]] = {k: {} for k in KINDS}
        # parametric names (e.g. detuned targets 'f_T+0.05'): kind -> [(predicate, factory, doc)]
        self._patterns: Dict[str, List[Any]] = {k: [] for k in KINDS}

    def add_pattern(self, kind: str, predicate: Callable[[str], bool],
                    factory: Callable[[str], Any], doc: str = "") -> None:
        """Register a family of names: ``get(kind, name)`` returns ``factory(name)``."""
        self._patterns[kind].append((predicate, factory, doc))

    def _pattern(self, kind: str, name: str) -> Optional[Any]:
        for pred, fac, _ in self._patterns[kind]:
            if pred(name):
                return fac
        return None

    def add(self, kind: str, name: str, obj: Any, doc: str = "",
            aliases: Optional[List[str]] = None, replace: bool = False) -> Any:
        if kind not in KINDS:
            raise ValueError(f"unknown registry kind {kind!r}; one of {KINDS}")
        if name in self._items[kind] and not replace:
            raise ValueError(f"{kind} {name!r} is already registered")
        if not doc:
            doc = ((getattr(obj, "__doc__", None) or "").strip().splitlines() or [""])[0]
        self._items[kind][name] = Entry(kind, name, obj, doc, list(aliases or []))
        for a in aliases or []:
            self._alias[kind][a] = name
        return obj

    def resolve(self, kind: str, name: str) -> str:
        return self._alias[kind].get(name, name)

    def has(self, kind: str, name: str) -> bool:
        return self.resolve(kind, name) in self._items[kind] or self._pattern(kind, name) is not None

    def get(self, kind: str, name: str) -> Any:
        key = self.resolve(kind, name)
        if key in self._items[kind]:
            return self._items[kind][key].obj
        fac = self._pattern(kind, name)
        if fac is not None:
            return lambda: fac(name)
        try:
            return self._items[kind][key].obj
        except KeyError:
            raise KeyError(f"unknown {kind} {name!r}; registered: "
                           f"{', '.join(sorted(self._items[kind])) or '(none)'}") from None

    def check(self, kind: str, name: str, where: str) -> None:
        if not self.has(kind, name):
            from .config import ConfigError
            raise ConfigError(f"{where}: unknown {kind} {name!r}; registered: "
                              f"{', '.join(sorted(self._items[kind])) or '(none)'}")

    def names(self, kind: str) -> List[str]:
        return sorted(self._items[kind])

    def entries(self, kind: str) -> List[Entry]:
        return [self._items[kind][n] for n in self.names(kind)]


REGISTRY = Registry()


def register(kind: str, name: str, doc: str = "", aliases: Optional[List[str]] = None,
             replace: bool = False) -> Callable[[Any], Any]:
    """Decorator: register ``obj`` under ``kind``/``name`` in the global registry."""
    def deco(obj: Any) -> Any:
        return REGISTRY.add(kind, name, obj, doc=doc, aliases=aliases, replace=replace)
    return deco


def get(kind: str, name: str) -> Any:
    _load_builtins()
    return REGISTRY.get(kind, name)


def names(kind: str) -> List[str]:
    _load_builtins()
    return REGISTRY.names(kind)


def describe() -> Dict[str, List[Dict[str, Any]]]:
    _load_builtins()
    return {k: [{"name": e.name, "doc": e.doc, "aliases": e.aliases} for e in REGISTRY.entries(k)]
            for k in KINDS}


_LOADED = False
_LOADING = False
_LOAD_ERROR: Optional[BaseException] = None


def _load_builtins() -> None:
    """Import the modules that register the built-in tasks, methods, targets and metrics."""
    global _LOADED, _LOADING, _LOAD_ERROR
    if _LOAD_ERROR is not None:
        raise RuntimeError(
            f"Built-in benchmark registry failed to load ({type(_LOAD_ERROR).__name__}: {_LOAD_ERROR}). "
            "Restart the process before trying again."
        ) from _LOAD_ERROR
    if _LOADED or _LOADING:
        return
    try:
        _LOADING = True
        import importlib
        import pkgutil

        from . import methods, metrics, targets  # noqa: F401
        from .lsq import targets as _lsq_targets  # noqa: F401  (registers the T-ML-12 targets)
        from .lsq import analysis as _lsq_analysis  # noqa: F401  (registers the analysis kind lsq-sweep)
        from . import suites
        for mod in sorted(m.name for m in pkgutil.iter_modules(suites.__path__)):
            importlib.import_module(f"{suites.__name__}.{mod}")
        from . import tasks  # noqa: F401  (generic task types: regression, lsq-sweep)
        _LOADED = True
    except BaseException as exc:
        # Imports can leave partial registrations behind, even when interrupted.
        _LOAD_ERROR = exc
        raise
    finally:
        _LOADING = False
