"""T-ML-11 analysis: outcome branches of the declared rule on synthetic rows."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
T11 = os.path.join(os.path.dirname(HERE), "experiments", "grant_kan", "T-ML-11")
sys.path.insert(0, T11)
import analyse_tml11 as A  # noqa: E402
import full_tml11 as F  # noqa: E402
import stats11 as S  # noqa: E402


def rows_from(factors, seeds=range(1, 11), base=0.4, extra=None):
    """factors[method] = MSE multiplier vs A (scalar or per-cell list of 8)."""
    rows = []
    for ci, (d, h) in enumerate(A.CELLS):
        for m, f in factors.items():
            fm = f[ci] if isinstance(f, (list, tuple)) else f
            for s in seeds:
                e = base * fm * (1 + 0.001 * s)
                rows.append(dict(tag="full", dataset=d, horizon=h, method=m, seed=s, lradj="type1",
                                 epochs=10, returncode=0, mse=e, mae=e * 1.1, nan=False,
                                 n_test=A.TEST_WINDOWS.get((d, h), 1000)))
    return rows + (extra or [])


def test_sign_test_8_of_8():
    p, pos, neg = S.sign_test_p([1.1] * 8)
    assert (pos, neg) == (8, 0) and abs(p - 0.0078125) < 1e-12


def test_holm_needs_8_of_8_first_step():
    p7 = S.sign_test_p([1.1] * 7 + [0.9])[0]
    assert p7 > 0.025
    assert S.holm([p7, 0.5]) == [False, False]


def test_win_win():
    res, _, _ = A.full(rows_from({"A": 1.0, "B": 1.2, "C": 1.3, "D": 1.0}))
    assert res["A_vs_B"]["outcome"] == "win" and res["A_vs_C"]["outcome"] == "win"
    assert res["wording_primary"] == A.WORDING[("win", "win")]


def test_win_other():
    res, _, _ = A.full(rows_from({"A": 1.0, "B": 1.2, "C": [1.3] * 7 + [0.7], "D": 1.0}))
    assert res["A_vs_B"]["outcome"] == "win" and res["A_vs_C"]["outcome"] != "win"
    assert res["wording_primary"] == A.WORDING[("win", "other")]


def test_equivalence_and_win_C():
    res, _, _ = A.full(rows_from({"A": 1.0, "B": [1.01, 0.99] * 4, "C": 1.3, "D": 1.0}))
    assert res["A_vs_B"]["outcome"] == "equivalence"
    assert res["wording_primary"] == A.WORDING[("eqne", "win")]


def test_not_established_both():
    res, _, _ = A.full(rows_from({"A": 1.0, "B": [1.5, 0.6] * 4, "C": [1.5, 0.6] * 4, "D": 1.0}))
    assert res["A_vs_B"]["outcome"] == "not established"
    assert res["wording_primary"] == A.WORDING[("eqne", "eqne")]


def test_loss():
    res, _, _ = A.full(rows_from({"A": 1.0, "B": 0.8, "C": 1.3, "D": 1.0}))
    assert res["A_vs_B"]["outcome"] == "loss"
    assert res["wording_primary"] == A.WORDING[("loss", "any")]


def test_A_vs_D_wording_and_secondary_uncorrected():
    res, _, _ = A.full(rows_from({"A": 1.0, "B": 1.2, "C": 1.3, "D": 1.0, "DLinear": 1.1}))
    assert res["secondary"]["D"]["outcome"] in ("equivalence", "not established")
    assert res["wording_AD"] == A.WORDING_AD
    assert res["secondary"]["DLinear"]["outcome"] == "win"
    assert res["no_sota_claim"] is True


def test_missing_cells_and_seed_count_reported():
    rows = [r for r in rows_from({"A": 1.0, "B": 1.2, "C": 1.3}) if r["seed"] <= 5]
    res, _, _ = A.full(rows)
    assert res["cells_with_fewer_seeds_than_expected"]
    assert ("ETTh1", 96, "D") in [tuple(x) for x in res["missing_arm_cells"]]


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


def test_latex_tables(tmp_path):
    _, med, mae = A.full(rows_from({"A": 1.0, "B": 1.2, "C": 1.3, "D": 1.0}))
    t = A.latex_table(med, mae, A.ARMS, "tab:x", "cap")
    assert t.count(r"\\") >= 10 and "0.40" in t and r"\toprule" in t
    assert "0.417" in A.latex_reported()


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


def test_p7_patchtst_ettm1_descriptive_and_not_short():
    rows = [r for r in rows_from({"A": 1.0, "B": 1.2, "C": 1.3, "D": 1.0, "PatchTST": 0.9, "DLinear": 1.1})
            if not (r["method"] == "PatchTST" and r["dataset"] == "ETTm1" and r["seed"] > 3)]
    res, _, _ = A.full(rows)
    assert not any(k.endswith("|PatchTST") and k.startswith("ETTm1")
                   for k in res["cells_with_fewer_seeds_than_expected"])
    # closure M2: a reduced-seed method enters no test at all, not even on its 10-seed ETTh1 cells
    assert "PatchTST" not in res["secondary"]
    d = res["descriptive_reduced_seeds"]["PatchTST"]
    assert set(d) == {f"{ds}|{h}" for ds in ("ETTh1", "ETTm1") for h in (96, 192, 336, 720)}
    for k, v in d.items():
        lo, hi = v["spread_mse"]  # rule 4: every median comes with its spread
        assert lo <= v["median_mse"] <= hi
        assert v["n_seeds"] == (3 if k.startswith("ETTm1") else 10)
    assert "A_vs_B" in res and "A_vs_C" in res
    assert "DLinear" in res["secondary"]  # full-seed baselines still get the uncorrected test


def test_p7_reported_patchtst_ettm1_values():
    # Primary sources, read 2026-10-22:
    # Nie et al. 2023, arXiv:2211.14730v2, Table 9, supervised PatchTST/42, ETTm1 block,
    # column L = 96 (header "96(48)"). The L = 336 column (0.290/0.342 ... 0.420/0.424) equals
    # Table 3 and must NOT be used.
    nie = {96: (0.321, 0.360), 192: (0.362, 0.384), 336: (0.392, 0.402), 720: (0.450, 0.435)}
    # Liu et al. 2024 (iTransformer), arXiv:2310.06625v4, Table 10, input length 96, PatchTST, ETTm1.
    liu = {96: (0.329, 0.367), 192: (0.367, 0.385), 336: (0.399, 0.410), 720: (0.454, 0.439)}
    r = A.REPORTED_PATCHTST_ETTM1
    assert r["Nie2023-Tab9-L96"] == nie and r["Liu2024-Tab10"] == liu
    assert (0.290, 0.342) not in r["Nie2023-Tab9-L96"].values()


def test_p7_bases_table_caption_and_reported_column():
    res, med, mae = A.full(rows_from({"A": 1.0, "B": 1.2, "C": 1.3, "D": 1.0, "PatchTST": 0.9}))
    t = A.latex_table(med, mae, ("A",) + A.BASES, "tab:signals-bases", "cap", reported=A.reported_column())
    assert "reported" in t
    etm = [ln for ln in t.splitlines() if ln.startswith("ETTm1 & 720")][0]
    assert etm.rstrip(" \\\\").split(" & ")[-2:] == ["0.450", "0.435"]
    eth = [ln for ln in t.splitlines() if ln.startswith("ETTh1 & 96")][0]
    assert eth.rstrip(" \\\\").split(" & ")[-2:] == ["--", "--"]
    rep_t = A.latex_reported()
    assert "0.321" in rep_t and "0.454" in rep_t and "0.417" in rep_t
    src = open(A.__file__, encoding="utf-8").read()
    assert "PatchTST on ETTm1: 3 seeds (1--3)" in src
