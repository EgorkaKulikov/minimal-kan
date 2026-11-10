"""Tests of the fig:bases generator (experiments/paper-ml/paper_gen/gen_fig_bases.py).

Checks the plotted values against independent properties of the basis (partition of unity, support,
the quadratic B-spline profile for family B, agreement with the paper-M kernel profiles for T, EP, ET),
determinism of the PDF, and that the figure fragment carries the label used by the manuscript.
"""
import hashlib
import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
PG = os.path.join(ROOT, "experiments", "paper-ml", "paper_gen")


def _load():
    spec = importlib.util.spec_from_file_location("gfb", os.path.join(PG, "gen_fig_bases.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, PG)
    spec.loader.exec_module(mod)
    return mod


GFB = _load()
# frozen copy of the paper-M reference kernel (stdlib only; see tests/data/README.md)
M_CORE = os.path.abspath(os.path.join(ROOT, "tests", "data", "paper_m_numerics"))


def bspline2(tau):
    if tau < 1:
        return tau * tau / 2
    if tau < 2:
        return (-2 * tau * tau + 6 * tau - 3) / 2
    return (3 - tau) ** 2 / 2


@pytest.fixture(scope="module")
def data():
    return GFB.compute()


def test_partition_of_unity_and_support(data):
    f = data["full_T"]
    cols = f["omega"]
    assert len(cols) == GFB.N + 2
    for i in range(len(f["t"])):
        assert abs(sum(c[i] for c in cols) - 1.0) < 1e-13
        assert sum(1 for c in cols if abs(c[i]) > 1e-14) <= 3


def test_B_profile_is_quadratic_bspline(data):
    om = data["profiles"][0]["Omega"]
    assert data["profiles"][0]["family"] == "B"
    for tau, v in zip(data["tau"], om):
        assert abs(v - bspline2(tau)) < 1e-14


@pytest.mark.reference
def test_profiles_match_paper_M_kernel(data):
    # load under a unique name: a bare `import core` can pick up another module named `core`
    spec = importlib.util.spec_from_file_location("paper_m_core", os.path.join(M_CORE, "core.py"))
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    X = C.uniform_grid(GFB.A, GFB.B_, GFB.N)
    fams = {"T": C.fam_T(2.5), "H": C.fam_H(1.0, 1.0, "pq"), "EP": C.fam_EP(-2.0, 1.0),
            "ET": C.fam_ET(0.5, 2.5)}
    for r in data["profiles"][1:]:
        ref = C.profile(fams[r["family"]], X, GFB.J, data["tau"])
        assert max(abs(a - b) for a, b in zip(r["Omega"], ref)) < 1e-12, r["family"]


def test_outputs_deterministic_and_labelled(tmp_path):
    out1, out2 = tmp_path / "a", tmp_path / "b"
    GFB.main(["--out", str(out1)])
    GFB.main(["--out", str(out2)])
    h = [hashlib.sha256((o / "fig_bases.pdf").read_bytes()).hexdigest() for o in (out1, out2)]
    assert h[0] == h[1]
    assert (out1 / "fig_bases.pdf").stat().st_size > 5000
    tex = (out1 / "fig_bases_fig.tex").read_text()
    assert r"\label{fig:bases}" in tex and "generated/fig_bases.pdf" in tex
    j = json.load(open(out1 / "fig_bases.json"))
    assert [p["family"] for p in j["profiles"]] == ["B", "T", "H", "EP", "ET"]
