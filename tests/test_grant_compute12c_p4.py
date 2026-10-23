"""Tests of protocol T-ML-12c-p4: equal sample duration (M1), CPU/wall noise check (M2), noise-share rule
(M3), smoke gate in the chain (M4), roles, per-round shuffle, dropped curve K (minors)."""
import json
import math
import os
import random
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
EXP = os.path.join(HERE, "..", "experiments", "grant_kan", "T-ML-12c")
sys.path.insert(0, EXP)

import analyse12c as AN  # noqa: E402
import time12c as TM  # noqa: E402


class Sim:
    """Virtual machine: a call of duration d is preempted k ~ Poisson(lam * d) times, each costing delta of
    wall time (not CPU time). Purely additive noise per event, as on a shared machine."""

    def __init__(self, lam, delta, seed):
        self.t = self.c = 0.0
        self.lam, self.delta = lam, delta
        self.rng = random.Random(seed)

    def poisson(self, mu):
        L, k, p = math.exp(-mu), 0, 1.0
        while True:
            p *= self.rng.random()
            if p <= L:
                return k
            k += 1

    def fn(self, d):
        def f():
            self.t += d + self.poisson(self.lam * d) * self.delta
            self.c += d
        return f


def _ratio(t0, seed, d_short=0.01, d_long=0.1, lam=60.0, delta=0.005, reps=30):
    s = Sim(lam, delta, seed)
    fns = {"short": {"fwd": s.fn(d_short), "fb": s.fn(2 * d_short)},
           "long": {"fwd": s.fn(d_long), "fb": s.fn(2 * d_long)}}
    res, info = TM.interleave(fns, reps, seed, t0=t0, clock=lambda: s.t, cpu=lambda: s.c)
    wall = min(res["long"]["fwd"]) / min(res["short"]["fwd"])
    cpu = min(res["long"]["fwd_cpu"]) / min(res["short"]["fwd_cpu"])
    return wall, cpu, info


def test_equal_duration_gives_unbiased_ratio_for_10x_calls():
    true = 10.0
    eq = [math.log(_ratio(0.1, s)[0] / true) for s in range(60)]
    raw = [math.log(_ratio(0.0, s)[0] / true) for s in range(60)]
    bias_eq, bias_raw = sum(eq) / len(eq), sum(raw) / len(raw)
    assert abs(bias_eq) < 0.01                 # equal-duration samples: no systematic bias
    assert bias_raw > 0.03                     # one call per sample: r inflated (shorter call cleaner)
    w, c, info = _ratio(0.1, 0)
    assert abs(c / true - 1) < 1e-9            # CPU-time minimum ignores preemption
    assert info["n"]["short"]["fwd"] == 10 and info["n"]["long"]["fwd"] == 1
    assert info["t0"] == 0.1 and 0 < info["rho"] < 1


def test_n_calls():
    assert TM.n_calls(0.01, 0.1) == 10 and TM.n_calls(0.15, 0.1) == 1 and TM.n_calls(0.03, 0.0) == 1
    assert TM.n_calls(0.0, 0.1) >= 1


def test_order_reshuffled_every_round_and_seeded():
    def run(seed):
        log = []
        fns = {k: {"fwd": (lambda k=k: log.append(k)), "fb": (lambda: None)} for k in "abcde"}
        TM.interleave(fns, 6, seed, t0=0.0)
        calls = log[TM.NCAL * 5:]                              # skip calibration
        return [tuple(calls[i:i + 5]) for i in range(0, len(calls), 5)]
    o1, o2 = run(7), run(7)
    assert o1 == o2 and len(o1) == 6 + TM.WARMUP
    assert len(set(o1)) > 1                                    # not one fixed order for all rounds


def test_cpu_wall_ratio_marks_noisy_only_when_enabled():
    flat = [4.5, 4.6, 4.5]
    assert TM.noisy_block(flat, rho=0.85, rho_min=0.90)
    assert not TM.noisy_block(flat, rho=0.95, rho_min=0.90)
    assert not TM.noisy_block(flat, rho=0.50, rho_min=None)    # 4-thread modes: no CPU/wall check
    assert TM.noisy_block([4.0, 5.2], rho=0.99, rho_min=0.90)  # load1 range still counts


def test_run_mode_passes_info_ids_and_uses_pause():
    seen, pauses = [], []

    def attempt_fn(bi, blk, attempt, rnd):
        return {}, [1.0, 1.0], attempt == 1, {"rho": 0.97}

    def write_fn(bi, blk, attempt, rnd, res, samples, noisy, valid, final, info=None):
        seen.append((bi, attempt, noisy, final, info["rho"]))

    st = TM.run_mode([{"x": 1}], attempt_fn, write_fn, ids=[17], pause=lambda b, s: pauses.append((b, s)))
    assert seen == [(17, 1, True, False, 0.97), (17, 2, False, True, 0.97)]
    assert pauses == [({"x": 1}, TM.PAUSE_RETRY)] and st["noisy_attempts"] == 1


def test_record_has_roles_cpu_wall_and_n():
    blk = {"kind": "cell", "target": "c_a", "eps": 1e-5, "d_in": 1, "K": 16,
           "roles": {TM.lkey("fourier", None, None, 16): ["fourier", "fourier_per"]}}
    r = {v: [3.0, 1.0, 2.0] for v in ("fwd", "fb", "fwd_cpu", "fb_cpu")}
    info = {"rho": 0.96, "rho_min": 0.9, "t0": 0.1, "n": {TM.lkey("fourier", None, None, 16): {"fwd": 7, "fb": 3}}}
    rec = TM.record(blk, 0, "fourier", None, None, 16, r, 1, "f64", False, 1, 1, [4.0, 4.2], False, True, True,
                    info=info)
    assert rec["roles"] == ["fourier", "fourier_per"] and rec["protocol"] == "p4"
    assert rec["cpu_wall"] == {"rho": 0.96, "rho_min": 0.9} and rec["n_fwd"] == 7 and rec["n_fb"] == 3


def _plan(n):
    return [{"kind": "cell", "target": f"c_{i}", "eps": 1e-5} for i in range(n)] + \
           [{"kind": "cell", "target": "s_x", "eps": 1e-5}]


def _write(tmp_path, recs):
    p = tmp_path / "t.jsonl"
    base = {"protocol": "p4", "threads": 1, "prec": "f64", "kind": "cell", "eps": 1e-5}
    p.write_text("\n".join(json.dumps(dict(base, **r)) for r in recs) + "\n")
    return str(p)


def test_noise_share_rule_triggers_above_20_percent(tmp_path):
    recs = [{"target": f"c_{i}", "final": True, "noisy": i < 3} for i in range(10)]
    recs.append({"target": "s_x", "final": True, "noisy": True})          # not class C: not counted
    ns = AN.noise_share(_write(tmp_path, recs), _plan(10))
    assert ns["noisy"] == 3 and ns["classC_cell_blocks"] == 10 and ns["triggered"]
    recs = [{"target": f"c_{i}", "final": True, "noisy": i < 2} for i in range(10)]
    assert not AN.noise_share(_write(tmp_path, recs), _plan(10))["triggered"]   # 20 % exactly: not > 20 %
    plan = _plan(10) + [{"kind": "cell", "target": f"c_{i}", "eps": 1e-3} for i in range(10)]
    recs = [{"target": f"c_{i}", "final": True, "noisy": i < 3} for i in range(10)]
    recs += [{"target": f"c_{i}", "eps": 1e-3, "final": True, "noisy": False} for i in range(10)]
    ns = AN.noise_share(_write(tmp_path, recs), plan, eps=1e-5)          # only blocks at eps_H count
    assert ns["classC_cell_blocks"] == 10 and ns["triggered"]


def test_rerun_supersedes_noisy_block(tmp_path):
    recs = [{"target": f"c_{i}", "final": True, "noisy": i < 3} for i in range(10)]
    recs += [{"target": "c_0", "final": True, "noisy": False, "rerun": True}]
    ns = AN.noise_share(_write(tmp_path, recs), _plan(10))
    assert ns["noisy"] == 2 and not ns["triggered"]


def test_apply_noise_rule_marks_not_tested_and_keeps_descriptive():
    hyp = {"HC-train": {"verdict": {"outcome": "win"}}, "HC-inf": {"verdict": {"outcome": "equivalence"}}}
    AN.apply_noise_rule(hyp, {"triggered": True})
    assert hyp["HC-train"]["verdict"]["outcome"] == "not tested due to load"
    assert hyp["HC-train"]["verdict"]["descriptive_outcome"] == "win"
    hyp2 = {"HC-train": {"verdict": {"outcome": "win"}}}
    assert AN.apply_noise_rule(hyp2, {"triggered": False})["HC-train"]["verdict"]["outcome"] == "win"


def test_crossover_report_lists_dropped_K():
    plan = [{"kind": "curve", "d_in": 1, "K": K} for K in (8, 16, 32, 64)]
    times = {("phi_hat", "T", K, 1): (1.0, 1.0) for K in (8, 32, 64)}
    times.update({(m, None, K, 1): (b, b) for K, b in ((8, 0.5), (32, 2.0), (64, 4.0))
                  for m in ("fourier", "rbf", "cheb_loop", "cheb_vec")})
    rep = AN.crossover_report(times, plan)
    assert rep["dropped_K"] == [16]
    assert rep["bases"]["fourier"]["K_star"] == 32 and rep["bases"]["fourier"]["K_star_is_upper_bound"]


def test_load_times_p3_reads_cpu_min_and_median(tmp_path):
    rec = {"protocol": "p4", "threads": 1, "prec": "f64", "kind": "cell", "target": "c_a", "eps": 1e-5,
           "valid": True, "final": True, "method": "rbf", "family": None, "K": 8, "d_in": 1,
           "fwd_min": 1.0, "fb_min": 2.0, "fwd_cpu_min": 0.9, "fb_cpu_min": 1.9, "fwd_med": 1.5, "fb_med": 2.5}
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps(rec) + "\n")
    assert AN.load_times_p3(str(p), stat="cpu_min")[0][("c_a", 1e-5)][("rbf", None, 8, 1)] == (0.9, 1.9)
    assert AN.load_times_p3(str(p), stat="med")[0][("c_a", 1e-5)][("rbf", None, 8, 1)] == (1.5, 2.5)


def test_chain_runs_smoke_gate_before_full_timing():
    s = open(os.path.join(EXP, "chain2_12c_then_11.sh")).read()
    i_smoke = s.index('"${CMDS[@]}"')
    i_full = s.index('"${CMD12[@]}"')
    assert i_smoke < i_full and "--max-blocks 2" in s and "mktemp -d" in s
    gate = s[i_smoke:i_full]
    assert "$((5 * $1)) -ge" in gate and "exit 3" in gate and "exit 2" in gate
