"""Tests of protocol T-ML-12 r10 (plan-critique-protocols-9: N1-N6, m-a, m-c)."""
import math, sys, os
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from grant_bench import edges12 as E, lattice12 as L, modeL12 as ML, modeL12_cfg as C, targets12 as T
from grant_bench import methods


@pytest.mark.parametrize("delta", [0.0, 0.02, 0.3])
def test_bspl_edges_at_endpoints_all_K(delta):          # N2
    a, b = -1.0 - delta, 1.0 + delta
    K_all = sorted({E.feasible_K("bspl", (P - 1) // d + 1) for d in (1, 2) for P in ML.p_grid(d)} | set(range(4, 1600)))
    for K in K_all:
        F = E.features(E.spec("bspl", K, a=a, b=b, k=3), np.array([-1.0, 1.0, a, b]))
        assert np.all(np.isfinite(F)) and np.allclose(F.sum(axis=1), 1.0, atol=1e-12)


def test_et_stage1_admissible():                        # N3
    et = [c for c in C.stage1("phi_hat") if c.get("family") == "ET"]
    assert len(et) == 2
    for c in et:
        assert any(C.admissible(c, K) for K in (10, 50, 200, 1000))


def test_class_c_damping_restored_and_shift_capped():  # N4, m-c
    assert T.MU_C == 1.0
    for n in T.r9_names():
        for comp in T.get(n).sig:
            if comp[0] == "damped" and n.startswith(("c_d", "a3")):
                assert comp[1] == 1.0
    T.check_lattice()


def test_cond_is_not_a_gate():                          # N1
    r = {"status": "ok", "rmse": 1e-6, "cond2": 1e16, "cond2_nz": 1e16}
    assert ML.counts(r, 1e-5)
    assert not hasattr(ML, "cheb_K_max")          # r11 (NB1): withdrawn


def test_fourier_per_is_declared():                     # m-a
    assert "fourier_per" in C.METHODS and len(C.stage1("fourier_per")) == 10


def test_rbf_grid_has_layernorm_axis():                 # N6, as amended by r11 (NM3)
    g = methods.grids([2, 5, 1])["rbf"]
    assert len(g) == 16 and {c["ln"] for c in g} == {True, False} and all(c["base"] for c in g)
