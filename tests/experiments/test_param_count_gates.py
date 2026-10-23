"""T-ML-12 r13: tests of check_gates_r13.py on synthetic gates / jsonl / times files (no real data)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "paper-ml", "T-ML-12", "scripts"))
import check_gates_r13 as CG  # noqa: E402

GATES_OK = """== cond2_nz
c_hk_mid   0.001 phi_hat:96[96](0c) B:128[128](0c)
   rho 0.001 B:rho=1.33,s=1,k=1
n(cheb, 0.001) = 1: H(cheb, eps) not testable; H12(eps) stated against all bases except Chebyshev
   remaining Chebyshev cell signs: {'c_hk_mid': 1}
n(cheb, 1e-05) = 1: H(cheb, eps) not testable; H12(eps) stated against all bases except Chebyshev
   remaining Chebyshev cell signs: {'c_hk_mid': 1}
failed / not-computed nodes in non-censored cells (m3): {m3}
== seconds per node at P >= 768 per edge (m5; median over targets, max)
   B|[1,1] 768:10s/12s 1536:80s/90s
== rank / K of final fits (M-B; min..max over seeds; rcond = 1e-12)
   c_hk_mid|B                   complete rank-deficient nodes: none
   c_hk_mid|cheb                complete rank-deficient nodes: 1536:0.981
   a2|B                         stopped  rank-deficient nodes: none
{tail}GATES PRINTED Thu Oct 22 10:00:00 2026
"""


def row(method="B", status="ok", rmse=1e-3):
    r = {"target": "c_hk_mid", "cls": "mixed", "method": method, "P_budget": 768, "status": status}
    if status == "ok":
        r["final"] = [{"seed": 1, "status": "ok", "rmse": rmse}, {"seed": 2, "status": "ok", "rmse": rmse}]
    return r


def setup(tmp_path, m3=0, tail="", rows=None, scale=1.0):
    g, j, t = tmp_path / "g.txt", tmp_path / "p.jsonl", tmp_path / "t.json"
    g.write_text(GATES_OK.replace("{m3}", str(m3)).replace("{tail}", tail))
    j.write_text("".join(json.dumps(r) + "\n" for r in (rows or [row(), row("cheb")])))
    t.write_text(json.dumps({"B|[1,1]": {"768": {"median": 10 * scale, "max": 12, "n": 3},
                                         "1536": {"median": 80 * scale, "max": 90, "n": 3}}}))
    return ["--gates", str(g), "--jsonl", str(j), "--times", str(t), "--n-tasks-synthetic", "168"]


def test_parse_reads_only_gate_sections():
    g = CG.parse_gates(GATES_OK.replace("{m3}", "0").replace("{tail}", ""))
    assert g["printed"] and not g["traceback"] and g["m3"] == 0 and g["rcond"] == "1e-12"
    assert [n for _, n, _ in g["cheb"]] == [1, 1]
    assert g["states"] == {"complete": 2, "stopped": 1} and g["partial"] == []
    assert g["rank_def"] == ["c_hk_mid|cheb: 1536:0.981"]
    assert "rho" not in json.dumps(g, default=str) and "phi_hat:96" not in json.dumps(g, default=str)


def test_projection_formula():
    times = {"B|[1,1]": {"768": {"median": 10.0}, "1536": {"median": 80.0}}}
    grid = {1: [8, 16, 768, 1024, 1536]}.__getitem__
    total, l_cpuh, det = CG.project([("t", "B", 1, 0)], times, grid)
    sec = (10.0 + 10.0 * (1024 / 768) ** 3 + 80.0) * (1 + CG.SMALL_FRAC)
    assert abs(l_cpuh - sec / 3600) < 1e-12 and abs(total - l_cpuh - CG.OTHER_CPUH) < 1e-12
    assert det["missing"] == []


def test_pass_branch(tmp_path, capsys):
    assert CG.main(setup(tmp_path)) == 0
    assert "DECISION: LAUNCH" in capsys.readouterr().out


def test_budget_fail_branch(tmp_path, capsys):
    assert CG.main(setup(tmp_path, scale=100.0)) == 2
    out = capsys.readouterr().out
    assert "DECISION: NO LAUNCH (budget" in out and "(i) A - only classes C and P;" in out and "(v) L [2,1]" in out


def test_m3_logged_not_gating(tmp_path, capsys):
    # T-ML-12-p12 m3: the number is printed, it is not a stop condition
    assert CG.main(setup(tmp_path, m3=2)) == 0
    out = capsys.readouterr().out
    assert "m3 failed / not-computed nodes in non-censored cells: 2 (logged, not a stop gate" in out
    assert "GATE FAILED" not in out and "DECISION: LAUNCH" in out


def test_gate_fail_nonok_rows_only(tmp_path, capsys):
    rows = [row(), row("cheb"), row("rbf", status="no admissible configuration")]
    assert CG.main(setup(tmp_path, m3=2, rows=rows)) == 1
    out = capsys.readouterr().out
    assert "GATE FAILED: non-ok pilot rows" in out and "DECISION: NO LAUNCH (gate failed)" in out


def test_gate_fail_divergence_and_nonok(tmp_path, capsys):
    rows = [row(), row("cheb", rmse=float("nan")), row("rbf", status="no admissible configuration")]
    assert CG.main(setup(tmp_path, rows=rows)) == 1
    out = capsys.readouterr().out
    assert "divergences (non-finite rmse)" in out and "non-ok pilot rows" in out


def test_gate_fail_traceback_and_both_fail(tmp_path, capsys):
    assert CG.main(setup(tmp_path, m3=1, tail="Traceback (most recent call last):\n", scale=100.0)) == 1
    assert "Traceback in the gates file" in capsys.readouterr().out


def test_gate_fail_no_times(tmp_path, capsys):
    args = setup(tmp_path)
    os.remove(args[5])
    assert CG.main(args) == 1
    assert "budget projection not computable" in capsys.readouterr().out
