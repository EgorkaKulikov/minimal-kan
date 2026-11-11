"""Timing procedure of the edge-evaluation-cost study (former T-ML-12c ``time12c.py``, protocol p4).

One timing sample of a layer part (forward / forward+backward) is n consecutive calls timed together,
n = ceil(t0 / t_cal) (t_cal = minimum of NCAL calibration calls), stored per call; layers are interleaved
round-robin over WARMUP + reps rounds, the order reshuffled every round (seed 100 * block_seed + round).
Noise rule: a block is noisy if the load1 range over the block exceeds DELTA_L or (1 thread) the CPU/wall
ratio is below RHO_MIN; a noisy block is retried up to MAX_TRIES times after an untimed pause.
Simplification of ``mkbench run`` against the former driver: no second round of re-queued noisy blocks
(a cell is one block); the mode warm-up runs once per process and mode.
"""
from __future__ import annotations

import math
import os
import random
import time
from typing import Any, Dict, List

from . import _t12c_plan as P
from ._t12c_layers import make

DELTA_L, RHO_MIN, T0, NCAL, PAUSE_RETRY, MAX_TRIES, WARMUP, WARM, BATCH = \
    1.0, 0.90, 0.1, 3, 20.0, 3, 3, 120.0, 4096
_WARMED: set = set()


def noisy_block(samples, delta=DELTA_L, rho=None, rho_min=None) -> bool:
    if (max(samples) - min(samples)) > delta:
        return True
    return rho_min is not None and rho is not None and rho < rho_min


def n_calls(t_cal: float, t0: float = T0) -> int:
    return 1 if t0 <= 0 else max(1, int(math.ceil(t0 / max(t_cal, 1e-9))))


def interleave(fns, reps, seed, t0=T0, warmup=WARMUP, on_round=None):
    clock, cpu = time.perf_counter, time.process_time
    names = sorted(fns)
    n = {}
    for nm in names:
        n[nm] = {}
        for part in ("fwd", "fb"):
            ts = []
            for _ in range(NCAL):
                a = clock()
                fns[nm][part]()
                ts.append(clock() - a)
            n[nm][part] = n_calls(min(ts), t0)
    res = {nm: {"fwd": [], "fb": [], "fwd_cpu": [], "fb_cpu": []} for nm in names}
    wall = cput = 0.0
    for r in range(warmup + reps):
        order = list(names)
        random.Random(100 * seed + r).shuffle(order)
        for nm in order:
            for part in ("fwd", "fb"):
                f, k = fns[nm][part], n[nm][part]
                w0, c0 = clock(), cpu()
                for _ in range(k):
                    f()
                w1, c1 = clock(), cpu()
                if r >= warmup:
                    res[nm][part].append((w1 - w0) / k)
                    res[nm][part + "_cpu"].append((c1 - c0) / k)
                    wall += w1 - w0
                    cput += c1 - c0
        if r >= warmup and on_round is not None:
            on_round()
    return res, {"n": n, "rho": (cput / wall if wall > 0 else None), "t0": t0}


def _build(blk, dt):
    import torch
    torch.manual_seed(0)
    x = 2 * torch.rand(BATCH, blk["d_in"], dtype=dt) - 1
    layers = {}
    for m, fam, shape, K in blk["layers"]:
        torch.manual_seed(0)
        layers[P.layer_key(m, fam, shape, K)] = make(m, K, blk["d_in"], dt, fam, shape)
    return layers, x


def _fns(layers, x):
    import torch

    def fwd(lay):
        def f():
            with torch.no_grad():
                lay(x)
        return f

    def fb(lay):
        def g():
            lay.zero_grad(set_to_none=True)
            (lay(x.detach().requires_grad_(True)) ** 2).mean().backward()
        return g
    return {nm: {"fwd": fwd(lay), "fb": fb(lay)} for nm, lay in layers.items()}


def _warm(blk, dt, seconds, t0):
    if seconds <= 0:
        return
    layers, x = _build(blk, dt)
    fns = _fns(layers, x)
    t_end = time.time() + seconds
    while time.time() < t_end:
        interleave(fns, 1, 0, t0=t0)


def _q(v, f):
    v = sorted(v)
    return v[int(round(f * (len(v) - 1)))]


def _record(blk, bi, key, r, th, prec, attempt, samples, noisy, valid, final, info) -> Dict[str, Any]:
    m, fam, shape, K = __import__("json").loads(key)
    n = info.get("n", {}).get(key, {})
    rec = {"protocol": "p4", "kind": blk["kind"], "target": blk["target"], "eps": blk["eps"], "block": bi,
           "method": m, "family": fam, "shape": shape, "K": K, "d_in": blk["d_in"],
           "roles": blk.get("roles", {}).get(key, []), "threads": th, "prec": prec, "stub": False,
           "attempt": attempt, "round": 1, "rerun": False, "valid": bool(valid), "noisy": bool(noisy),
           "final": bool(final),
           "load": {"before": samples[0], "after": samples[-1], "range": max(samples) - min(samples),
                    "samples": samples},
           "cpu_wall": {"rho": info.get("rho"), "rho_min": info.get("rho_min")},
           "t0": info.get("t0"), "n_fwd": n.get("fwd"), "n_fb": n.get("fb")}
    for v in ("fwd", "fb", "fwd_cpu", "fb_cpu"):
        rec[v + "_min"] = min(r[v])
        rec[v + "_q10"] = _q(r[v], .1)
        rec[v + "_med"] = _q(r[v], .5)
        rec[v + "_iqr"] = [_q(r[v], .25), _q(r[v], .75)]
    rec["ops"] = P.ops_per_input(m, K, fam or "T")
    rec["mem"] = P.memory_per_input(m, K, 8 if prec == "f64" else 4, fam or "T")
    return rec


def measure_block(blk, bi: int, threads: int, prec: str, task) -> List[Dict[str, Any]]:
    """All attempts of one block in one mode -> former raw rows (one per layer and attempt)."""
    import torch
    torch.set_num_threads(threads)
    dt = torch.float64 if prec == "f64" else torch.float32
    reps, t0 = int(task.p("reps", 30)), float(task.p("t0", T0))
    check = bool(task.p("noise_check", True))
    if (threads, prec) not in _WARMED:
        _warm(blk, dt, float(task.p("warm", WARM)), t0)
        _WARMED.add((threads, prec))
    rows: List[Dict[str, Any]] = []
    tries = int(task.p("max_tries", MAX_TRIES))
    for attempt in range(1, tries + 1):
        if attempt > 1:
            _warm(blk, dt, float(task.p("pause_retry", PAUSE_RETRY)), t0)
        layers, x = _build(blk, dt)
        samples = [os.getloadavg()[0]]
        res, info = interleave(_fns(layers, x), reps, 1000 * bi + attempt, t0=t0,
                               on_round=lambda: samples.append(os.getloadavg()[0]))
        samples.append(os.getloadavg()[0])
        info["rho_min"] = RHO_MIN if threads == 1 else None
        noisy = check and noisy_block(samples, rho=info.get("rho"), rho_min=info["rho_min"])
        final = (not noisy) or attempt == tries
        for key, r in res.items():
            rows.append(_record(blk, bi, key, r, threads, prec, attempt, samples, noisy, check and not noisy,
                                final, info))
        if not noisy:
            break
    return rows
