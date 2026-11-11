"""T-ML-11 analysis (protocol p8 / p8d): outcome branches of the declared rule on synthetic rows."""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
T11 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "experiments", "paper-ml", "T-ML-11")
# frozen copies of the protocol texts (see tests/data/README.md)
# Decisive passages of the author's working protocols T-ML-11-p8 (p8d) and T-ML-11-p9 (not published).
# Copied verbatim (whitespace-normalised) on 2026-11-11, when the protocol files were removed from the
# repository; the tests below keep the code constants from drifting from the agreed wording.
PROTOCOL_P8D_PASSAGES = (
    "Arms A–D and DLinear: our runs with the TSLib data pipeline (commit 4e938a1), the same split, test windows, metrics and seeds 1–10; median (IQR) over seeds. PatchTST, iTransformer and TimeKAN were not rerun on the full grid because of their CPU cost (for a rerun on ETTh1 at horizon 96 see the supplementary); their numbers are as reported for look-back window 96 [Nie et al. 2023, Table 9, L = 96; Liu et al. 2024, Table 10 (also PatchTST); Huang et al. 2025, Table 1]. DLinear at window 96 is also given as reported in [Liu et al. 2024, Table 10; Huang et al. 2025, Table 1]. Reported numbers come from other training protocols, hyperparameters and seeds; the comparison of arm A with them is descriptive and enters no hypothesis.",
    "iTransformer (official scripts, official hyperparameters) and TimeKAN (authors' code, commit 3a7c366, with the same seed and test-window patches) were rerun on ETTh1 at horizon 96 with seeds 1–10; median (IQR) is shown next to the reported numbers. No tolerance or test is applied.",
)
PROTOCOL_P9_PASSAGES = (
    "In this protocol the calendar input does not reduce the error: the arm without calendar inputs is more accurate by X in all 8 cells. Trigonometric and B-spline edges on the calendar inputs are equivalent here, since for the chosen grid (n = 5 intervals on [−0.5, 0.5], γh ≤ 1.2) their bases nearly coincide (max |T − B| = 0.024).",
    "The models were trained with the standard TSLib schedule (type1, 10 epochs), under which the KAN arms do not reach early stopping on ETTh1; with a cosine schedule and 20 epochs the directions of the comparisons are the same (Table S…).",
)
sys.path.insert(0, T11)
import analyse_tml11 as A  # noqa: E402
import full_tml11 as F  # noqa: E402
import stats11 as S  # noqa: E402


def rows_from(factors, seeds=range(1, 11), base=0.4, supp=1.0, rerun=True):
    """factors[method] = MSE multiplier vs A (scalar or per-cell list of 8); A-D + DLinear rows,
    the supp block (cosine, 20 epochs, ETTh1, A-D) and the ETTh1 x H96 reruns (p8d)."""
    factors = dict({"D": 1.0, "DLinear": 1.1}, **factors)
    rows = []

    def add(d, h, m, s, e, lradj="type1", ep=10):
        rows.append(dict(tag="full", dataset=d, horizon=h, method=m, seed=s, lradj=lradj, epochs=ep,
                         returncode=0, mse=e, mae=e * 1.1, nan=False, n_test=A.TEST_WINDOWS.get((d, h), 1000)))
    for ci, (d, h) in enumerate(A.CELLS):
        for m, f in factors.items():
            fm = f[ci] if isinstance(f, (list, tuple)) else f
            for s in seeds:
                add(d, h, m, s, base * fm * (1 + 0.001 * s))
    for h in A.HORIZONS:
        for m in A.ARMS:
            for s in seeds:
                add("ETTh1", h, m, s, base * (1.0 if m == "A" else supp) * (1 + 0.001 * s), "cosine", 20)
    if rerun:
        for m in A.RERUN_H96:
            for s in seeds:
                add("ETTh1", 96, m, s, 0.39 * (1 + 0.001 * s))
    return rows


def run_full(factors, **kw):
    rows = rows_from(factors, **kw)
    assert A.completeness(rows) == []
    return A.full(rows)[0]


def test_sign_test_8_of_8():
    p, pos, neg = S.sign_test_p([1.1] * 8)
    assert (pos, neg) == (8, 0) and abs(p - 0.0078125) < 1e-12


def test_holm_needs_8_of_8_first_step():
    p7 = S.sign_test_p([1.1] * 7 + [0.9])[0]
    assert p7 > 0.025
    assert S.holm([p7, 0.5]) == [False, False]


def test_win_win():
    res = run_full({"A": 1.0, "B": 1.2, "C": 1.3})
    assert res["A_vs_B"]["outcome"] == "win" and res["A_vs_C"]["outcome"] == "win"
    assert res["wording_primary"] == A.WORDING[("win", "win")]


def test_win_other_7_of_8_is_not_a_win():
    res = run_full({"A": 1.0, "B": 1.2, "C": [1.3] * 7 + [0.7]})
    assert res["A_vs_B"]["outcome"] == "win" and res["A_vs_C"]["outcome"] != "win"
    assert res["wording_primary"] == A.WORDING[("win", "other")]


def test_equivalence_and_win_C():
    res = run_full({"A": 1.0, "B": [1.01, 0.99] * 4, "C": 1.3})
    assert res["A_vs_B"]["outcome"] == "equivalence"
    assert res["wording_primary"] == A.WORDING[("eqne", "win")]


def test_not_established_both():
    res = run_full({"A": 1.0, "B": [1.5, 0.6] * 4, "C": [1.5, 0.6] * 4})
    assert res["A_vs_B"]["outcome"] == "not established"
    assert res["wording_primary"] == A.WORDING[("eqne", "eqne")]


def test_loss():
    res = run_full({"A": 1.0, "B": 0.8, "C": 1.3})
    assert res["A_vs_B"]["outcome"] == "loss"
    assert res["wording_primary"] == A.WORDING[("loss", "any")]


def test_secondary_only_D_and_DLinear():
    res = run_full({"A": 1.0, "B": 1.2, "C": 1.3, "D": 1.0, "DLinear": 1.1})
    assert set(res["secondary"]) == {"D", "DLinear"}
    assert res["secondary"]["D"]["outcome"] in ("equivalence", "not established")
    assert res["wording_AD"] == A.WORDING_AD
    assert res["secondary"]["DLinear"]["outcome"] == "win"
    assert res["no_sota_claim"] is True


def test_transformers_only_descriptive_vs_reported():
    res = run_full({"A": 1.0, "B": 1.2, "C": 1.3})
    for m in ("PatchTST", "iTransformer", "TimeKAN"):
        assert m not in res["secondary"]
    d = res["descriptive_vs_reported"]
    assert set(d) == {"PatchTST[N]", "PatchTST[L]", "iTransformer[L]", "TimeKAN[H]", "DLinear[L]", "DLinear[H]"}
    assert all("p" not in v for per in d.values() for v in per.values())
    assert len(d["TimeKAN[H]"]) == 8


def test_reported_numbers_verbatim_from_p8():
    # T-ML-11-p8, "Опубликованные числа", spot cells (MSE/MAE)
    R = A.REPORTED
    assert R[("PatchTST", "N")][("ETTm1", 96)] == (0.321, 0.360)
    assert R[("PatchTST", "N")][("ETTh1", 720)] == (0.480, 0.471)
    assert R[("PatchTST", "L")][("ETTm1", 720)] == (0.454, 0.439)
    assert R[("iTransformer", "L")][("ETTh1", 96)] == (0.386, 0.405)
    assert R[("TimeKAN", "H")][("ETTh1", 336)] == (0.445, 0.434)
    assert R[("DLinear", "L")][("ETTm1", 336)] == (0.413, 0.413)
    assert R[("DLinear", "H")][("ETTh1", 720)] == (0.513, 0.510)
    assert R[("PatchTST", "H")][("ETTh1", 96)] == (0.460, 0.447)
    assert ("PatchTST", "H") not in A.REP_MAIN  # p8: PatchTST [H] only in supplementary
    # ETTh1 average of TimeKAN [H] = 0.417 / 0.427 (published Avg row)
    th = [R[("TimeKAN", "H")][("ETTh1", h)] for h in A.HORIZONS]
    assert round(sum(x[0] for x in th) / 4, 3) == 0.417 and round(sum(x[1] for x in th) / 4, 3) == 0.427
    assert all(len(v) == 8 for v in R.values())


def test_completeness_blocks_outcomes(tmp_path):
    rows = rows_from({"A": 1.0, "B": 1.2, "C": 1.3})
    short = [r for r in rows if not (r["method"] == "C" and r["dataset"] == "ETTm1" and r["horizon"] == 720
                                     and r["seed"] > 7)]
    assert any("ETTm1|720|C" in p for p in A.completeness(short))
    assert any("supp|ETTh1|96|A" in p for p in A.completeness(
        [r for r in rows if not (r["lradj"] == "cosine" and r["horizon"] == 96 and r["method"] == "A" and r["seed"] == 1)]))
    assert any("ETTh1|96|TimeKAN" in p for p in A.completeness(
        [r for r in rows if not (r["method"] == "TimeKAN" and r["seed"] == 4)]))
    extra = rows + [dict(rows[0], seed=11)]
    assert any("extra [11]" in p for p in A.completeness(extra))
    dup = rows + [dict(rows[0])]
    assert any("duplicate" in p for p in A.completeness(dup))
    win = [dict(r, n_test=999) if i == 3 else r for i, r in enumerate(rows)]
    assert any("test windows" in p for p in A.completeness(win))
    failed = [dict(r, returncode=1, mse=None) if (r["method"] == "B" and r["seed"] == 2 and r["horizon"] == 192
                                                  and r["lradj"] == "type1") else r for r in rows]
    assert any("failed [2]" in p for p in A.completeness(failed))
    p = tmp_path / "short.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in short))
    out = subprocess.run([sys.executable, os.path.join(T11, "analyse_tml11.py"), "--mode", "full", "--raw", str(p),
                          "--out", str(tmp_path), "--tables", str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 2 and "INCOMPLETE" in out.stdout
    assert not (tmp_path / "full-analysis.json").exists()


def test_supplementary_rerun_and_supp_block():
    res = run_full({"A": 1.0, "B": 1.2, "C": 1.3}, supp=1.1)
    rr = res["supplementary"]["rerun_ETTh1_H96"]
    assert set(rr) == {"iTransformer", "TimeKAN", "note"}
    q1, q3 = rr["TimeKAN"]["iqr_mse"]
    assert q1 <= rr["TimeKAN"]["median_mse"] <= q3 and rr["TimeKAN"]["n_seeds"] == 10
    assert rr["TimeKAN"]["reported_mse"] == {"TimeKAN[H]": 0.367}
    assert rr["note"] == A.SUPP_RERUN_TEXT
    sb = res["supplementary"]["supp_block"]
    assert sb["sign_A_vs_B"]["A_better"] == 4 and len(sb["cells"]) == 4
    assert sb["limitation"] == "длина задана расписанием type1" and "p" not in sb["sign_A_vs_B"]


def test_cli_tables_and_caption(tmp_path):
    rows = rows_from({"A": 1.0, "B": 1.2, "C": 1.3})
    p = tmp_path / "full.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = subprocess.run([sys.executable, os.path.join(T11, "analyse_tml11.py"), "--mode", "full", "--raw", str(p),
                          "--out", str(tmp_path), "--tables", str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    res = json.loads((tmp_path / "full-analysis.json").read_text())
    assert res["A_vs_B"]["outcome"] == "win"
    t = (tmp_path / "tab_tml11_bases.tex").read_text()
    assert A.CAPTION_P8D in t and "TimeKAN [H], reported" in t and "PatchTST [H]" not in t
    eth = [ln for ln in t.splitlines() if ln.startswith("ETTh1 & 96")][0]
    assert eth.rstrip(" \\").split(" & ")[-2:] == ["0.397", "0.412"]  # DLinear [H], last reported column
    assert "scriptsize[" in (tmp_path / "tab_tml11_arms.tex").read_text()  # median [IQR]
    assert "rerun on ETTh1 at horizon 96" in (tmp_path / "tab_tml11_supp.tex").read_text()


def test_caption_p8d_verbatim_against_protocol():
    got = tuple(" ".join(s.replace("--", "–").split()) for s in (A.CAPTION_P8D, A.SUPP_RERUN_TEXT))
    assert got == PROTOCOL_P8D_PASSAGES


def test_full_driver_order_and_counts():
    # T-ML-11-p7: PatchTST x ETTm1 has seeds 1-3 (12 runs instead of 40).
    j = F.jobs()
    assert len(j) == 8 * 8 * 10 - 28
    assert j[0]["dataset"] == "ETTh1" and j[0]["horizon"] == 96
    assert all(x["method"] == "PatchTST" and x["dataset"] == "ETTm1" for x in j[-12:])
    assert not any(x["method"] == "PatchTST" and x["dataset"] == "ETTm1" for x in j[:-12])
    assert len(F.jobs(exclude=("ETTm1:TimeKAN",))) == 8 * 8 * 10 - 28 - 40
    assert len(F.jobs(supp=True)) == 640 - 28 + 160


def test_p7_seed_sets():
    j = F.jobs()
    pm = sorted({x["seed"] for x in j if x["method"] == "PatchTST" and x["dataset"] == "ETTm1"})
    ph = sorted({x["seed"] for x in j if x["method"] == "PatchTST" and x["dataset"] == "ETTh1"})
    assert pm == [1, 2, 3] and ph == list(range(1, 11))
    for m in ("A", "B", "C", "D", "DLinear", "iTransformer", "TimeKAN"):
        for d in ("ETTh1", "ETTm1"):
            assert sorted({x["seed"] for x in j if x["method"] == m and x["dataset"] == d}) == list(range(1, 11))
    for h in (96, 192, 336, 720):
        assert sum(1 for x in j if x["method"] == "PatchTST" and x["dataset"] == "ETTm1" and x["horizon"] == h) == 3




def test_gates_branches():
    good = [dict(tag="pilot", dataset="ETTh1", horizon=96, method=m, seed=s, lradj="type1", epochs=10,
                 returncode=0, mse=0.4 + 0.01 * s, mae=0.4, nan=False, n_test=2785)
            for m in ("A", "B", "TimeKAN") for s in (1, 2)]
    g = A.gates(good, cpu_h_measured=100.0)
    assert g["gate_nan"] and g["gate_seed"] and g["gate_windows"] and g["timekan_admitted"]
    assert g["gate_budget"] and not g["over_stop"]
    bad = good + [dict(good[0], method="C", returncode=1, mse=None)] * 2
    assert not A.gates(bad)["gate_nan"]
    flat = [dict(r, mse=0.4) for r in good]
    assert not A.gates(flat)["gate_seed"]
    wrong = good + [dict(good[0], method="PatchTST", n_test=2784)]
    assert not A.gates(wrong)["gate_windows"]
    assert A.gates(good, cpu_h_measured=150.0)["over_stop"]
    cos = [dict(tag="pilot", dataset="ETTh1", horizon=96, method="A", seed=s, lradj="cosine", epochs=ep,
                returncode=0, mse=0.4, mae=0.4, nan=False, vali_min=(0.50 if ep == 10 else 0.49))
           for s in (1, 2) for ep in (10, 20)]
    assert A.gates(good + cos)["supp_block"]



# ---- T-ML-11-p9: exhaustive outcome wording (validation M1) ----

def test_equivalence_and_loss_C_uses_p9_row():
    res = run_full({"A": 1.0, "B": [1.0001, 0.9999] * 4, "C": 0.986})
    assert res["A_vs_B"]["outcome"] == "equivalence" and res["A_vs_C"]["outcome"] == "loss"
    assert res["wording_key"] == ["eqne", "loss"]
    assert res["wording_primary"] == A.WORDING[("eqne", "loss")]
    assert res["wording_primary"] != A.WORDING[("eqne", "eqne")]
    assert res["X_p9_percent"] > 0 and "by X" not in res["wording_primary_filled"]
    assert res["wording_primary_filled"].count("%") == 1


def test_wording_covers_every_outcome_pair_or_raises():
    for b in A.OUTCOMES:
        for c in A.OUTCOMES:
            assert A.WORDING_KEY[(b, c)] in A.WORDING
            assert A.wording(b, c) == A.WORDING[A.WORDING_KEY[(b, c)]]
    assert A.wording("equivalence", "loss") == A.WORDING[("eqne", "loss")]
    assert A.wording("not established", "loss") == A.WORDING[("eqne", "loss")]
    with pytest.raises(A.UndeclaredOutcome):
        A.wording("equivalence", "parity")


def test_secondary_caveats_p9_and_supp_ratio():
    res = run_full({"A": 1.0, "B": 1.2, "C": 1.3, "D": 1.1}, supp=1.00003)
    assert "nn.Linear" in res["secondary"]["D"]["caveat_p9"]
    assert "undertraining" in res["secondary"]["DLinear"]["caveat_p9"]
    sb = res["supplementary"]["supp_block"]
    assert abs(sb["median_ratio_B_over_A"] - 1.00003) < 1e-9
    assert sb["schedule_text_p9"] == A.SUPP_SCHEDULE_P9


def test_p9_texts_verbatim_against_protocol():
    got = tuple(" ".join(s.split()) for s in (A.WORDING[("eqne", "loss")], A.SUPP_SCHEDULE_P9))
    assert got == PROTOCOL_P9_PASSAGES
