"""Blocks of the kan2 step-time runs (former ``experiments/kan2/scripts/ec2_timing.py`` = EC2-t and
``ex2_timing.py`` = EX2-t): ``ec2t-step`` (one stored EC2t-<cfg>.json, one cell per variant) and ``ex2t-step``
(the stored EX2-timing.json, damped harmonic ET(1,5), one cell per variant).

Both former runs: one process, 1 torch thread, 3 discarded warm-up rounds, 20 repeats, variants round-robin;
repeat = 50 Adam steps (time per step) + 1 LBFGS step call, init seed 1.  Only the stored runs are analysed
(criterion 1 of a timing experiment); a re-measurement is not ported (machine-dependent), so ``run_step``
refuses.  A record keeps the former per-variant dict of the run (times, LBFGS function evaluations, stored
t_tol) and the run-level fields under ``run_meta``.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ...registry import REGISTRY
from ...tasks.base import Cell
from ._task import Block, add_block

CFG1 = ("f2e2", "ET15", "EP27")                         # [1,1]
CFG2 = ("P1k2", "P2m2")                                 # [2,R,1]
VAR1 = ("B", "theta", "interp", "spec", "spec_hat", "CB3", "CHEB", "RBF", "FOURIER")   # former ec2_common.VAR1
VAR2 = ("B", "theta", "interp", "spec", "CB3", "CHEB", "RBF", "FOURIER", "mlp")        # former ec2_common.VAR2
EX2_VARS = ("B", "CB3", "CHEB", "RBF", "RBFw", "spec+0.05", "spec-0.05", "spec_hat_n", "FOURIER", "mlp",
            "spec")                                                                    # former ex2_common.VARS
META_EC2 = ("exp", "cfg", "warmup", "repeats", "adam_block", "order", "torch_num_threads", "env",
            "other_processes_after", "H_EC2a")
META_EX2 = ("exp", "target", "warmup", "repeats", "adam_block", "order", "torch_num_threads", "env",
            "ps_before", "ps_after", "other_processes_after", "valid")
# every time-valued (or load-dependent) field; func_evals (LBFGS function evaluations) is the non-time field
TIME_FIELDS = (r"^t_adam$", r"^t_lbfgs$", r"^med_t_adam$", r"^med_t_lbfgs$", r"^med_t_eval$", r"^t_tol",
               r"^run_meta$")
REFUSE = ("re-measurement of EC2-t / EX2-t is not ported (machine-dependent timing); only the stored runs "
          "are analysed")

REGISTRY.add("target", "kan2t:ec2", "ec2", doc="[timing_e] EC2-t step times, one stored run per EC2 setup")
REGISTRY.add("target", "kan2t:ex2", "ex2", doc="[timing_e] EX2-t step times, damped harmonic ET(1,5) [1,1]")
REGISTRY.add("metric", "lbfgs-evals", lambda model, data: float("nan"),
             doc="[timing_e] LBFGS function evaluations per step call (stored field func_evals of EC2-t)")


def _cell(key: str, target: str, run: str, variant: str, cfg: str = "") -> Cell:
    f = (("run", run),) + ((("cfg", cfg),) if cfg else ()) + (("variant", variant),)
    return Cell(key, target, f)


class Ec2t(Block):
    name = "ec2t-step"
    doc = "EC2-t: Adam step / LBFGS call time of every EC2 variant (stored runs EC2t-<cfg>.json)"
    resample_ignore = TIME_FIELDS

    def cells(self, task, key) -> List[Cell]:
        out = []
        for run in task.runs():
            if run.startswith("ec2t-"):
                cfg = run[len("ec2t-"):]
                out += [_cell(key, "kan2t:ec2", run, v, cfg) for v in (VAR1 if cfg in CFG1 else VAR2)]
        return out

    def run_step(self, task, cell, seed) -> Dict[str, Any]:
        raise NotImplementedError(REFUSE)

    def stored(self, task, key, run, raw) -> List[tuple]:
        if not run.startswith("ec2t-"):
            return []
        meta = {k: raw.get(k) for k in META_EC2}
        return [(_cell(key, "kan2t:ec2", run, v, raw["cfg"]), dict(m, run_meta=meta), {})
                for v, m in raw["results"].items()]


class Ex2t(Block):
    name = "ex2t-step"
    doc = "EX2-t: Adam step / LBFGS call time on the damped harmonic ET(1,5) (stored run EX2-timing.json)"
    resample_ignore = TIME_FIELDS

    def cells(self, task, key) -> List[Cell]:
        return [_cell(key, "kan2t:ex2", run, v) for run in task.runs() if run.startswith("ex2t")
                for v in EX2_VARS]

    def run_step(self, task, cell, seed) -> Dict[str, Any]:
        raise NotImplementedError(REFUSE)

    def stored(self, task, key, run, raw) -> List[tuple]:
        if not run.startswith("ex2t"):
            return []
        meta = {k: raw.get(k) for k in META_EX2}
        return [(_cell(key, "kan2t:ex2", run, v), dict(m, run_meta=meta), {}) for v, m in raw["results"].items()]


for _b in (Ec2t(), Ex2t()):
    add_block(_b)
