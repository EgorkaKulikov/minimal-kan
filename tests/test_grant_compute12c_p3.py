"""Tests of protocol T-ML-12c-p3 (load-robust amendment): noise rule, schedule, minimum, block ratios."""
import json
import os
import sys

import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
EXP = os.path.join(HERE, "..", "experiments", "grant_kan", "T-ML-12c")
sys.path.insert(0, EXP)

import analyse12c as AN  # noqa: E402
import compute12c as CC  # noqa: E402
import time12c as TM  # noqa: E402
from plan12c import k_per_edge  # noqa: E402

DT = torch.float64


def test_load_step_inside_block_is_noisy():
    assert TM.noisy_block([4.5, 4.6, 4.4, 5.9, 6.1, 6.0])            # step of ~1.6 during the block
    assert TM.noisy_block([4.0, 5.3, 4.1])                           # transient rise, back by the end


def test_steady_high_load_is_not_noisy():
    assert not TM.noisy_block([5.0, 5.3, 4.8, 5.2, 4.9])            # high but stable: no absolute level
    assert not TM.noisy_block([0.5, 0.6])


def test_time_block_samples_load_per_round():
    x = 2 * torch.rand(64, 1, dtype=DT) - 1
    layers = {m: CC.make(m, 16, 1, DT, "T" if m == "phi_hat" else None) for m in ("phi_hat", "fourier")}
    it = iter(range(100))
    samples = []
    TM.time_block(layers, x, reps=5, seed=0, samples=samples, sampler=lambda: float(next(it)))
    assert samples == [0.0, 1.0, 2.0, 3.0, 4.0]                     # one sample per measured round


def test_measure_marks_step_noisy_and_flat_clean():
    blk = {"kind": "curve", "target": None, "eps": None, "d_in": 1, "K": 16,
           "layers": [("phi_hat", "T", None, 16), ("fourier", None, None, 16)]}
    step = iter([4.0] * 3 + [5.5] * 100)
    _, s, noisy, _ = TM.measure(blk, 0, 1, 1, DT, 4, sampler=lambda: next(step), t0=0.0)
    assert noisy and len(s) == 6
    _, s, noisy, _ = TM.measure(blk, 0, 1, 1, DT, 4, sampler=lambda: 4.7, t0=0.0)
    assert not noisy


def test_schedule_retries_requeues_and_writes_every_attempt():
    outcome = {0: [True, True, True, True, False], 1: [False], 2: [True] * 6}
    calls, writes, sleeps = [], [], []

    def attempt_fn(bi, blk, attempt, rnd):
        calls.append((bi, attempt, rnd))
        return {}, [1.0, 1.0], outcome[bi].pop(0)

    def write_fn(bi, blk, attempt, rnd, res, samples, noisy, valid, final):
        writes.append((bi, attempt, rnd, noisy, valid, final))

    st = TM.run_mode([{}, {}, {}], attempt_fn, write_fn, sleep=sleeps.append)
    assert [c for c in calls if c[0] == 1] == [(1, 1, 1)]
    assert [c[1:] for c in calls if c[0] == 0] == [(1, 1), (2, 1), (3, 1), (1, 2), (2, 2)]
    assert [c[1:] for c in calls if c[0] == 2] == [(1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2)]
    assert calls.index((0, 1, 2)) > calls.index((2, 3, 1))           # re-queued after the first pass
    assert (0, 2, 2, False, True, True) in writes                    # block 0: valid in round 2
    assert (2, 3, 2, True, False, True) in writes                    # block 2: final noisy, invalid
    assert len(writes) == len(calls)
    assert st == {"attempts": 12, "noisy_attempts": 10, "noisy_blocks": 1}
    assert all(p == TM.PAUSE_RETRY for p in sleeps)


def _cells(spec):
    return {(t, m, e): {"target": t, "method": m, "eps": e, "node": n, "dim": 1}
            for (t, m, e), n in spec.items() if n is not None}


def _blocks(n, slow):
    """n class-C cells; phi at P=96, cheb at 48; cell i timed with a uniform slowdown slow[i]."""
    eps = 1e-5
    spec, blocks = {}, {}
    Kp, Kc = k_per_edge("phi_hat", 96, 1), k_per_edge("cheb", 48, 1)
    for i in range(n):
        t = f"c_x{i}"
        spec[(t, "phi_hat", eps)] = 96
        spec[(t, "cheb", eps)] = 48
        f = slow[i]
        blocks[(t, eps)] = {("phi_hat", "T", Kp, 1): (1e-3 * f, 2e-3 * f),
                            ("cheb_loop", None, Kc, 1): (9e-3 * f, 9e-3 * f),
                            ("cheb_vec", None, Kc, 1): (5e-3 * f, 5e-3 * f)}
    return _cells(spec), blocks


def test_ratio_invariant_to_uniform_slowdown():
    cells, b1 = _blocks(8, [1.0] * 8)
    _, b2 = _blocks(8, [1.0, 1.7, 2.3, 3.1, 1.2, 4.0, 1.05, 2.0])   # load differs between blocks
    r1 = AN.analyse({}, cells, {}, 1e-5, 1, b1)
    r2 = AN.analyse({}, cells, {}, 1e-5, 1, b2)
    for a, b in zip(r1, r2):
        assert abs(a["r"] - 2.5) < 1e-12 and abs(b["r"] - 2.5) < 1e-12
    v1, v2 = AN.verdict(r1, 0.05), AN.verdict(r2, 0.05)
    for k in ("n", "plus", "minus", "p", "outcome"):
        assert v1[k] == v2[k]
    assert abs(v1["median_r"] - v2["median_r"]) < 1e-12


def test_cell_reads_only_its_own_block():
    cells, blocks = _blocks(2, [1.0, 1.0])
    del blocks[("c_x1", 1e-5)]
    glob = {k: (1e-9, 1e-9) for k in blocks[("c_x0", 1e-5)]}        # must not be used in p3 mode
    rows = {r["target"]: r for r in AN.analyse(glob, cells, {}, 1e-5, 1, blocks)}
    assert abs(rows["c_x0"]["r"] - 2.5) < 1e-12
    assert "excluded" in rows["c_x1"]["note"]


def test_load_times_p3_uses_min_valid_final(tmp_path):
    base = {"protocol": "p3", "threads": 1, "prec": "f64", "d_in": 1, "family": None, "K": 16,
            "method": "fourier", "fwd_min": 1.0, "fb_min": 2.0, "fwd_med": 9.0, "fb_med": 9.0}
    recs = [dict(base, kind="cell", target="c_a", eps=1e-5, valid=True, final=True),
            dict(base, kind="cell", target="c_b", eps=1e-5, valid=False, final=True, noisy=True),
            dict(base, kind="cell", target="c_c", eps=1e-5, valid=False, final=False),
            dict(base, kind="curve", target=None, eps=None, valid=True, final=True),
            dict(base, kind="curve", target=None, eps=None, valid=True, final=True, threads=4, K=32)]
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    cell, curve = AN.load_times_p3(str(p))
    assert cell == {("c_a", 1e-5): {("fourier", None, 16, 1): (1.0, 2.0)}}
    assert curve == {("fourier", None, 16, 1): (1.0, 2.0)}


def test_record_has_min_and_load_range():
    blk = {"kind": "cell", "target": "c_a", "eps": 1e-5, "d_in": 1, "K": 16}
    r = {v: [3.0, 1.0, 2.0, 5.0] for v in ("fwd", "fb", "fwd_cpu", "fb_cpu")}
    rec = TM.record(blk, 0, "fourier", None, None, 16, r, 1, "f64", False, 2, 1, [4.0, 4.5, 4.2],
                    False, True, True)
    assert rec["fb_min"] == 1.0 and rec["load"]["range"] == 0.5 and rec["protocol"] == TM.PROTOCOL
