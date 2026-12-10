"""Network comparisons of kan2 (former experiments/kan2): special minimal-spline edges vs B, nodal (QI)
parametrisation and competitor bases (CB3, Chebyshev, RBF, Fourier, MLP) in trained KANs.

Shared modules for the comparison experiments of this suite: ``_targets`` (1D targets f2 / ET / EP and
grids), ``_nets`` (networks, ml-13 init), ``_train`` (setup, Adam + LBFGS with E_test checkpoints).
Experiment EC2 (training part; EC2t timing goes to suite timing_e): task ``kan2-ec2``, one cell =
(method ec2:<variant>, target ec2:<cfg>), seeds 1-3 ([1,1]) / 1-10 ([2,R,1]); one-step sequential task so that
the stored records (``task_params.legacy_raw``, read in place) take part in ``mkbench analyse`` / ``resample``.
"""
from __future__ import annotations

import glob as _g
import os
import time
from typing import Any, Dict, List

from ...analysis import register_analysis
from ...common.archived_records import legacy_raw
from ...registry import REGISTRY, register
from ...tasks.base import Cell, Task
from . import analysis as _analysis

CFGS = ["f2e2", "ET15", "EP27", "P1k2", "P2m2"]
VARIANTS = ["B", "theta", "interp", "spec", "spec_hat", "CB3", "CHEB", "RBF", "FOURIER", "mlp"]
KEEP_OUT = ("status", "error")

for _v in VARIANTS:
    register("method", f"ec2:{_v}", doc=f"[kan2_compare_e] EC2 edge variant {_v}")(f"ec2:{_v}")
for _c in CFGS:
    REGISTRY.add("target", f"ec2:{_c}", f"ec2:{_c}", doc=f"[kan2_compare_e] EC2 configuration {_c}")
REGISTRY.add("metric", "ec2-E", lambda model, data: float("nan"),
             doc="[kan2_compare_e] relative L2 test error after Adam 3000 + LBFGS 25 (record field metrics.E)")
register_analysis("kan2-ec2", _analysis.analyse, _analysis.render)

_SETUP: Dict[str, Any] = {}


def _cell(var: str, cfg: str) -> Cell:
    return Cell(f"ec2:{var}", f"ec2:{cfg}", ())


def _planned():
    from ._train import VAR1, VAR2
    return [(v, c) for c in CFGS for v in (VAR1 if c in ("f2e2", "ET15", "EP27") else VAR2)]


@register("task", "kan2-ec2", doc="EC2: training stability and steps to tolerance, special/nodal/competitor edges")
class Ec2Task(Task):
    name = "kan2-ec2"
    needs_budget = False
    resample_ignore = (r"^t_train$", r"^t_wall$", r"^head_short$")

    def cells(self) -> List[Cell]:
        return [_cell(*c) for c in _planned()]

    def jobs(self):
        from ...common.layout import filter_seeds
        from ._train import SEEDS
        plan = [(c, s) for c in self.cells()
                for s in SEEDS[2 if c.target.split(":", 1)[1].startswith("P") else 1]]
        yield from filter_seeds(self.config, plan)

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def _raw_dir(self) -> str:
        p = self.config.task_params["ec1_raw"]
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.config.root, p))

    def input_paths(self, cell: Cell) -> tuple[str, ...]:
        from . import _train as T

        var, cfg = cell.method.split(":", 1)[1], cell.target.split(":", 1)[1]
        if "ec1_raw" not in self.config.task_params or (cfg not in T.CFG1 and var != "spec_hat"):
            return ()
        raw = self._raw_dir()
        paths = [T.ec1_path(raw, cfg)] if cfg in T.CFG1 else []
        if (cfg in T.CFG1 and cfg.startswith("f2")) or var == "spec_hat":
            paths.append(T.ec1_path(raw, cfg, hat=True))
        return tuple(paths)

    def run_step(self, cell: Cell, seed: int, step: Any, scale: float = 1.0) -> Dict[str, Any]:
        from . import _train as T
        t0 = time.perf_counter()
        var, cfg = cell.method.split(":", 1)[1], cell.target.split(":", 1)[1]
        raw = self._raw_dir()
        if cfg in T.CFG1:  # tau is read from EC1 for each run, not cached across launches
            S = T.setup(cfg, raw)
        else:
            if cfg not in _SETUP:
                _SETUP[cfg] = T.setup(cfg, raw)
            S = _SETUP[cfg]
        th = T.theta_hat(raw, cfg) if var == "spec_hat" else None
        r = T.run_seed(S, var, seed, th, scale)
        node = {"status": r["status"]} if r["status"] == "ok" else {"status": r["status"], "error": r["error"]}
        m = {k: v for k, v in r.items() if k not in KEEP_OUT}
        m.update(part=f"{cfg}_{var}", cfg=cfg, variant=var, arch="[1,1]" if S["d"] == 1 else "[2,R,1]",
                 tau=S["tau"], tau_src=S["tau_src"], theta=th, partial=False, head_short="port")
        return {"node": node, "metrics": m, "timing": {"seconds": time.perf_counter() - t0}}

    def stored_records(self) -> List[Dict[str, Any]]:
        pats = self.config.task_params.get("legacy_raw")
        if not pats:
            return []
        pats = [pats] if isinstance(pats, str) else list(pats)
        root = self.config.root
        files = sorted(f for p in pats for f in _g.glob(p if os.path.isabs(p) else os.path.join(root, p))
                       if not f.endswith(".stamp.json"))
        out = []
        for fpath in files:
            d = legacy_raw(fpath)[0]
            c = _cell(d["variant"], d["cfg"])
            for r in d["records"]:
                node = {"status": r["status"]} if r["status"] == "ok" else {"status": r["status"],
                                                                             "error": r.get("error")}
                m = {k: v for k, v in r.items() if k not in KEEP_OUT}
                m.update(part=d["part"], cfg=d["cfg"], variant=d["variant"], arch=d["arch"], tau=d["tau"],
                         tau_src=d["tau_src"], theta=d["theta"], partial=d["partial"],
                         head_short=d["stamp"]["repo"]["head_short"])
                out.append({"experiment": self.config.name, "cell": c.key, "factors": {}, "seed": int(r["seed"]),
                            "step": 0, "method": c.method, "method_name": c.method, "target": c.target,
                            "status": "ok", "node": node, "metrics": m, "timing": {}})
        return out


from . import ec1  # noqa: E402,F401  EC1 (experiments/coefficients-to-tolerance): task kan2-ec1, analysis ec1-param-count
from . import ex  # noqa: E402,F401  EX1 and EX2 (experiments/rbf-width-and-damped-harmonic): task kan2-ex, analysis kan2-ex
