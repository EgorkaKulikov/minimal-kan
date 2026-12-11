"""Experiment schema: dataclasses + YAML, validated on load.

A config fixes everything that parametrises a run, so that the run is a pure function of the
config, the code commit and the seeds::

    name: param-efficiency
    aliases: [T-ML-12]
    task: regression
    task_params: {n_train: 1000, n_test: 2000, n_val: 0}
    methods:
      - {name: minimal-kan, label: T, params: {family: T, gamma: 3.0, n: 8}}
      - {name: chebyshev-kan, params: {n_basis: 10}}
    targets: [f_T, runge]
    seeds: {data: 20261001, init: [1, 2, 3, 4, 5]}
    budget: {steps: 20000, check_every: 50, checkpoints: [5000, 20000]}
    stop: {metric: val, tol: 1.0e-12}
    metrics: [rmse_test, rmse_train]
    output: results

Seeds are kept separate (data / init / batch); ``stop.metric: test`` is refused unless
``stop.legacy_stop_on_test: true`` is set explicitly (used only to reproduce published runs).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Union

__all__ = ["ConfigError", "MethodSpec", "SeedSpec", "BudgetSpec", "StopSpec", "ExperimentConfig",
           "load_config", "OPTIMIZERS", "STOP_METRICS"]

OPTIMIZERS = ("adam", "lbfgs")
STOP_METRICS = ("val", "train", "test")


class ConfigError(ValueError):
    """Invalid experiment configuration (message names the offending field)."""


def _err(where: str, msg: str) -> ConfigError:
    return ConfigError(f"{where}: {msg}")


def _num(v: Any, kind: type, where: str, allow_none: bool = False) -> Any:
    """``v`` as ``kind`` (int or float); YAML strings such as '1e-3' are accepted.  ConfigError names
    ``where`` if ``v`` is not a number (or None without ``allow_none``)."""
    if v is None:
        if allow_none:
            return None
        raise _err(where, "is required")
    if isinstance(v, bool):
        raise _err(where, f"expected a number, got {v!r}")
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise _err(where, f"expected a number, got {v!r}") from None
    if kind is int:
        if not x.is_integer():
            raise _err(where, f"expected an integer, got {v!r}")
        return int(x)
    return x


def _int_list(v: Any, where: str, allow_none: bool = False) -> Optional[List[int]]:
    if v is None:
        if allow_none:
            return None
        raise _err(where, "is required")
    if isinstance(v, bool):
        raise _err(where, f"expected an integer or a list of integers, got {v!r}")
    if isinstance(v, int):
        return [v]
    if isinstance(v, dict) and set(v) == {"range"}:
        lo, hi = v["range"]
        return list(range(int(lo), int(hi)))
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, int) and not isinstance(x, bool)
                                                   for x in v):
        return [int(x) for x in v]
    raise _err(where, f"expected an integer, a non-empty list of integers or {{range: [lo, hi]}}, "
                      f"got {v!r}")


@dataclass
class MethodSpec:
    """One method of the comparison: registry name + constructor parameters."""
    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    label: Optional[str] = None

    @property
    def key(self) -> str:
        return self.label or self.name

    @classmethod
    def from_obj(cls, obj: Any, where: str) -> "MethodSpec":
        if isinstance(obj, str):
            return cls(name=obj)
        if not isinstance(obj, dict) or "name" not in obj:
            raise _err(where, f"a method is a registry name or {{name, params, label}}, got {obj!r}")
        unknown = set(obj) - {"name", "params", "label"}
        if unknown:
            raise _err(where, f"unknown keys {sorted(unknown)}")
        params = obj.get("params") or {}
        if not isinstance(params, dict):
            raise _err(f"{where}.params", "must be a mapping")
        return cls(name=str(obj["name"]), params=dict(params), label=obj.get("label"))


@dataclass
class SeedSpec:
    """Seeds of the three independent random streams (Bouthillier et al.)."""
    data: List[int]
    init: List[int]
    batch: Optional[List[int]] = None

    @classmethod
    def from_obj(cls, obj: Any, where: str = "seeds") -> "SeedSpec":
        if not isinstance(obj, dict):
            raise _err(where, "must be a mapping {data, init[, batch]}")
        unknown = set(obj) - {"data", "init", "batch"}
        if unknown:
            raise _err(where, f"unknown keys {sorted(unknown)}")
        return cls(data=_int_list(obj.get("data"), f"{where}.data"),
                   init=_int_list(obj.get("init"), f"{where}.init"),
                   batch=_int_list(obj.get("batch"), f"{where}.batch", allow_none=True))


@dataclass
class BudgetSpec:
    """Training budget: optimiser steps (epochs of full-batch training) and optional wall time."""
    steps: int
    optimizer: str = "adam"
    lr: float = 1e-2
    check_every: int = 50
    checkpoints: List[int] = field(default_factory=list)
    extend_to: Optional[int] = None
    time_s: Optional[float] = None
    batch_size: Optional[int] = None          # None = full batch

    @classmethod
    def from_obj(cls, obj: Any, where: str = "budget") -> "BudgetSpec":
        if not isinstance(obj, dict) or "steps" not in obj:
            raise _err(where, "must be a mapping with at least 'steps'")
        unknown = set(obj) - set(cls.__dataclass_fields__)
        if unknown:
            raise _err(where, f"unknown keys {sorted(unknown)}")
        b = cls(**obj)
        b.steps = _num(b.steps, int, f"{where}.steps")
        b.lr = _num(b.lr, float, f"{where}.lr")
        b.check_every = _num(b.check_every, int, f"{where}.check_every")
        b.extend_to = _num(b.extend_to, int, f"{where}.extend_to", allow_none=True)
        b.time_s = _num(b.time_s, float, f"{where}.time_s", allow_none=True)
        b.batch_size = _num(b.batch_size, int, f"{where}.batch_size", allow_none=True)
        if b.steps < 1:
            raise _err(f"{where}.steps", "must be >= 1")
        if b.optimizer not in OPTIMIZERS:
            raise _err(f"{where}.optimizer", f"one of {OPTIMIZERS}, got {b.optimizer!r}")
        if b.check_every < 1:
            raise _err(f"{where}.check_every", "must be >= 1")
        b.checkpoints = sorted(_num(k, int, f"{where}.checkpoints") for k in (b.checkpoints or []))
        if any(k < 1 for k in b.checkpoints):
            raise _err(f"{where}.checkpoints", "must be positive")
        if b.extend_to is not None and b.extend_to <= b.steps:
            raise _err(f"{where}.extend_to", "must exceed steps (doubling check)")
        return b


@dataclass
class StopSpec:
    """Early stop: training stops when ``metric`` RMSE <= ``tol`` (checked every check_every)."""
    metric: str = "val"
    tol: Optional[float] = None
    tols: List[float] = field(default_factory=list)   # tolerances whose first epoch is recorded
    legacy_stop_on_test: bool = False

    @classmethod
    def from_obj(cls, obj: Any, where: str = "stop") -> "StopSpec":
        if obj is None:
            return cls()
        if not isinstance(obj, dict):
            raise _err(where, "must be a mapping")
        unknown = set(obj) - set(cls.__dataclass_fields__)
        if unknown:
            raise _err(where, f"unknown keys {sorted(unknown)}")
        s = cls(**obj)
        if not isinstance(s.legacy_stop_on_test, bool):
            raise _err(f"{where}.legacy_stop_on_test", "must be a boolean")
        if s.metric not in STOP_METRICS:
            raise _err(f"{where}.metric", f"one of {STOP_METRICS}, got {s.metric!r}")
        if s.metric == "test" and not s.legacy_stop_on_test:
            raise _err(f"{where}.metric", "stopping on TEST data is refused; set "
                                          "'legacy_stop_on_test: true' only to reproduce a published run")
        s.tol = _num(s.tol, float, f"{where}.tol", allow_none=True)
        s.tols = [_num(t, float, f"{where}.tols") for t in (s.tols or [])]
        return s


@dataclass
class ExperimentConfig:
    name: str
    task: str
    methods: List[MethodSpec]
    targets: List[str]
    seeds: SeedSpec
    budget: Optional[BudgetSpec] = None   # required by tasks that train (Task.needs_budget)
    stop: StopSpec = field(default_factory=StopSpec)
    metrics: List[str] = field(default_factory=lambda: ["rmse_test", "rmse_train"])
    task_params: Dict[str, Any] = field(default_factory=dict)
    aliases: List[str] = field(default_factory=list)
    description: str = ""
    output: str = "results"
    root: Optional[str] = None          # directory of config.yaml (set by load_config)

    @property
    def output_dir(self) -> str:
        base = self.root or os.getcwd()
        return self.output if os.path.isabs(self.output) else os.path.join(base, self.output)

    @property
    def raw_path(self) -> str:
        return os.path.join(self.output_dir, "raw", "runs.jsonl")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("root", None)
        return d

    def validate(self, registry: Any = None) -> "ExperimentConfig":
        """Check registry names and let the task validate its own parameters."""
        if registry is None:
            from . import registry as registry_mod
            registry_mod._load_builtins()
            registry = registry_mod.REGISTRY
        registry.check("task", self.task, "task")
        task = registry.get("task", self.task)
        if getattr(task, "needs_budget", True) and self.budget is None:
            raise _err("budget", f"task {self.task!r} trains models: 'budget' (at least 'steps') is required")
        for i, m in enumerate(self.methods):
            registry.check("method", m.name, f"methods[{i}].name")
        keys = [m.key for m in self.methods]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            raise _err("methods", f"duplicate labels {dup}; give each repeated method a 'label'")
        for i, t in enumerate(self.targets):
            registry.check("target", t, f"targets[{i}]")
        for i, m in enumerate(self.metrics):
            registry.check("metric", m, f"metrics[{i}]")
        validate_config = getattr(task, "validate_config", None)
        if callable(validate_config):
            validate_config(self, registry)
        return self


_TOP_KEYS = {"name", "task", "methods", "targets", "seeds", "budget", "stop", "metrics",
             "task_params", "aliases", "description", "output"}


def config_from_dict(obj: Dict[str, Any], root: Optional[str] = None,
                     validate: bool = True) -> ExperimentConfig:
    if not isinstance(obj, dict):
        raise ConfigError("config: top level must be a mapping")
    unknown = set(obj) - _TOP_KEYS
    if unknown:
        raise ConfigError(f"config: unknown keys {sorted(unknown)}")
    for k in ("name", "task", "methods", "targets", "seeds"):
        if k not in obj:
            raise ConfigError(f"config: '{k}' is required")
    methods = obj["methods"]
    if not isinstance(methods, list) or not methods:
        raise ConfigError("methods: must be a non-empty list")
    targets = obj["targets"]
    if isinstance(targets, str):
        targets = [targets]
    if not isinstance(targets, list) or not targets:
        raise ConfigError("targets: must be a non-empty list of names")
    cfg = ExperimentConfig(
        name=str(obj["name"]), task=str(obj["task"]),
        methods=[MethodSpec.from_obj(m, f"methods[{i}]") for i, m in enumerate(methods)],
        targets=[str(t) for t in targets],
        seeds=SeedSpec.from_obj(obj["seeds"]),
        budget=BudgetSpec.from_obj(obj["budget"]) if obj.get("budget") is not None else None,
        stop=StopSpec.from_obj(obj.get("stop")),
        metrics=list(obj.get("metrics") or ["rmse_test", "rmse_train"]),
        task_params=dict(obj.get("task_params") or {}),
        aliases=[str(a) for a in (obj.get("aliases") or [])],
        description=str(obj.get("description", "")),
        output=str(obj.get("output", "results")), root=root)
    if not isinstance(cfg.task_params.get("legacy_stop_on_test", False), bool):
        raise _err("task_params.legacy_stop_on_test", "must be a boolean")
    if cfg.stop.metric == "val" and cfg.stop.tol is not None and \
            int(cfg.task_params.get("n_val", 0) or 0) <= 0:
        raise ConfigError("stop.metric: 'val' needs task_params.n_val > 0 (or use metric: train)")
    return cfg.validate() if validate else cfg


def load_config(source: Union[str, os.PathLike, Dict[str, Any]],
                validate: bool = True) -> ExperimentConfig:
    """Load a config from a YAML file, an experiment directory or a dict."""
    if isinstance(source, dict):
        return config_from_dict(source, validate=validate)
    path = os.fspath(source)
    if os.path.isdir(path):
        path = os.path.join(path, "config.yaml")
    if not os.path.isfile(path):
        raise ConfigError(f"config: file not found: {path}")
    import yaml
    with open(path, encoding="utf-8") as fh:
        obj = yaml.safe_load(fh)
    return config_from_dict(obj, root=os.path.dirname(os.path.abspath(path)), validate=validate)
