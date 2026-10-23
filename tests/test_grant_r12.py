"""Tests of protocol T-ML-12 r12 (plan-critique-protocols-11: M-A, M-B, m1-m5)."""
import importlib.util
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from grant_bench import methods, modeL12 as ML, peps12 as PE  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCR = os.path.join(ROOT, "experiments", "grant_kan", "T-ML-12", "scripts")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AN = _load("analyse_tml12_L")
RUN = _load("run_tml12")


def _node(P, rmse, seeds=range(1, 11), status="ok", cls="mixed", tgt="c_x", m="B", K=None):
    fin = [{"seed": s, "status": "ok", "rmse": rmse, "rank": K or P, "n_cols": K or P} for s in seeds]
    return {"target": tgt, "cls": cls, "method": m, "P_budget": P, "status": status, "final": fin,
            "seconds": 1.0}


def test_sweep_state():                                            # M-A
    g = ML.p_grid(1)
    hold = [[{"status": "ok", "rmse": 1e-6}] * 10] * 3
    miss = [[{"status": "ok", "rmse": 1e-2}] * 10] * 3
    assert ML.sweep_state(g, miss * 6, 1) == "complete"
    assert ML.sweep_state(g[:5], miss[:2] + hold, 1) == "stopped"
    assert ML.sweep_state(g[:5], hold[:2] + miss[:1] + hold[:2], 1) == "partial"
    assert ML.sweep_state(g[:2], hold[:2], 1) == "partial"           # < 3 nodes, crashed


def test_partial_sweep_gets_none_and_is_excluded():               # M-A + N1(c)
    nodes = [_node(P, 1e-2) for P in ML.p_grid(1)[:5]]             # crashed after 5 nodes, never reached
    cv = AN.curves(nodes, 1e-3, "cond2_nz", 1)
    c, comp = next(iter(cv.values()))
    assert len(c) == len(ML.p_grid(1)) and c[-1][1] is None and comp
    pe = [PE.p_eps(c, 1e-3, comp) for c, comp in cv.values()]
    assert all(x.censored and x.has_fail for x in pe)
    phi = [PE.PEps(64.0, 48.0, 64.0, False)] * 10
    r = PE.ratio(phi, pe, 1536, grid=ML.p_grid(1))
    assert r.sign == 0 and "N1(c)" in r.note                       # not a false censoring for phi_hat


def test_stopped_sweep_not_padded():                               # M-A
    g = ML.p_grid(1)
    nodes = [_node(P, 1e-2) for P in g[:3]] + [_node(P, 1e-6) for P in g[3:6]]
    cv = AN.curves(nodes, 1e-5, "cond2_nz", 1)
    c, comp = next(iter(cv.values()))
    assert len(c) == 6 and all(E is not None for _, E in c)
    pe = PE.p_eps(c, 1e-5, comp)
    assert not pe.censored and not pe.has_fail


def test_driver_resumes_partial(tmp_path):                         # M-A
    out = tmp_path / "x.jsonl"
    g = ML.p_grid(1)
    rows = [_node(P, 1e-2, tgt="c_hk_mid", m="B") for P in g[:4]]
    rows += [_node(P, 1e-6, tgt="c_hk_mid", m="rbf") for P in g[:3]]       # stopped
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
        fh.write('{"target": "c_hk_mid", "meth')                            # truncated line
    jobs = RUN.plan(["c_hk_mid"], ["B", "rbf", "cheb"], str(out))
    by = {j[1]: j for j in jobs}
    assert set(by) == {"B", "cheb"}                 # partial B resumed, stopped rbf done, cheb new
    assert by["B"][3] == 4 and len(by["B"][4]) == 4 and by["cheb"][3] == 0


def test_rcond_declared_and_used():                                # M-B
    assert ML.RCOND == 1e-12
    src = open(os.path.join(ROOT, "src", "grant_bench", "modeL12.py")).read()
    assert src.count("rcond=RCOND") == 2                           # selection and final refits
    X = np.linspace(-1, 1, 400)[:, None]
    y = np.sin(3 * X[:, 0])
    f, _, _ = ML.fit([{"kind": "cheb", "a": -1.0, "b": 1.0, "axis": 1.0}], 64, X, y,
                     cond=False, rcond=ML.RCOND)
    assert f.n_cols >= 1
    assert 0 < f.rank <= f.n_cols


def test_rank_rows_printed():                                      # M-B
    nodes = [_node(8, 1e-2, K=8), _node(12, 1e-2, K=12)]
    nodes[1]["final"][0]["rank"] = 9
    rr = AN.rank_rows(nodes)
    assert rr[0] == (8, 1.0, 1.0) and rr[1][1] == 0.75


def test_holm_family_fixed_untestable_p1():                       # m1
    ratios = {}
    for i in range(12):
        for b in AN.BASES:
            for e in AN.EPS:
                ratios[f"cond2_nz|c_{i}|{b}|{e:g}"] = {"sign": 1, "note": ""}
    for i in range(12):                                             # Chebyshev excluded everywhere at 1e-5
        ratios[f"cond2_nz|c_{i}|cheb|1e-05"] = {"sign": 0, "note": "Chebyshev did not reach eps: excluded (NB1)"}
    ch = AN.cheb_testable(ratios)
    assert not ch["1e-05"]["testable"] and ch["0.001"]["testable"]
    h = AN.hypotheses(ratios, ch)
    assert h["1e-05"]["bases"]["cheb"]["p"] == 1.0 and h["1e-05"]["bases"]["cheb"]["untestable"]
    assert h["0.001"]["bases"]["cheb"]["reject"]                    # family of 2 kept with p = 1
    assert "cheb" not in h["1e-05"]["H12"]["against"] and h["1e-05"]["H12"]["accepted"]
    assert AN.HOLM_FAMILY == 2


def test_cheb_signs_printed_when_not_testable():                   # m2
    ratios = {f"cond2_nz|c_{i}|cheb|0.001": {"sign": -1 if i < 3 else 0, "note": ""} for i in range(5)}
    ch = AN.cheb_testable(ratios)
    assert not ch["0.001"]["testable"] and list(ch["0.001"]["signs"].values()).count(-1) == 3


def test_fail_in_noncensored_counted():                            # m3
    cells = {"a": {"median": 64.0, "has_fail": 2}, "b": {"median": math.inf, "has_fail": 3},
             "c": {"median": 64.0, "has_fail": 0}}
    assert AN.fail_noncensored(cells)["n"] == 1


def test_rbf_fallback_16():                                        # m4
    g = methods.rbf_fallback_grid()
    assert len(g) == 16 and all(c["ln"] is False for c in g)
    assert len({json.dumps(c, sort_keys=True) for c in g}) == 16
    assert len(methods.grids([2, 5, 1])["rbf"]) == 16


def test_node_times_768():                                         # m5
    by = {("c_x", "B"): [_node(P, 1e-2) for P in ML.p_grid(1)]}
    t = AN.node_times(by)
    assert set(t["B|[1,1]"]) == {768, 1024, 1536}
