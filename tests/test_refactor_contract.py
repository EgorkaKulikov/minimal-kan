"""Reviewable compatibility baseline, independent of implementation module locations."""
import importlib
import inspect
import json

import pytest
import torch

from minimal_kan import basis as B, fit as F, nn as N
from minimal_kan_bench.config import config_from_dict
from minimal_kan_bench.runner import run_job
from minimal_kan_bench.tasks.base import get_task


EXPORTS = {
    "minimal_kan": "basis nn fit baselines __version__",
    "minimal_kan.basis": "GeneratingFunction Poly Trig LocalTrig Hyp LocalHyp ExpPair ExpRates TExp ExpTrig DampedTrig Custom local_frame_phi MinimalSplineBasis to_dense check_wronskian wronskian_values grid reference",
    "minimal_kan.nn": "EdgeSpec PARAMS edge_grid group_edges KANLayer BASE_INITS KAN KANLinear make_generating InitConfig INIT_SCHEMES INIT_LAYOUTS reference_functions project_to_basis",
    "minimal_kan.fit": "LsqResult lsq_fit_function lsq_sweep describe_basis fit_edge solve_linear_ode design evaluate Reflected rel_l2 rel_linf deriv_error QIOperator make_qi qi_fit KINDS refine refined_basis is_nested REFINE_TOL ShapeRange BoundedShape ReparamTrig ReparamHyp make_reparam dbasis_dshape edge_dshape ShapeTrajectory",
    "minimal_kan.baselines": "EdgeBasis INPUT_MAPS ChebyshevBasis FourierBasis SineBasis GaussianRBFBasis BSplineBasis bspline_sparse SparseBSplineLayer EdgeKANLayer EdgeKAN ModelInfo MLP ACTIVATIONS mlp_param_count mlp_width_for_budget PykanNet EffKANNet STRUCTURED_KINDS structured_basis structured_kan_layer structured_kan equalize_budget bspline_kan_layer bspline_kan rbf_layer cheb_layer cheb_vec_layer fourier_layer basis_kan_layer kan2_chebyshev kan2_fourier kan2_rbf kan2_cubic_bspline local_fused",
    "minimal_kan_bench": "__version__ ExperimentConfig MethodSpec SeedSpec BudgetSpec StopSpec ConfigError load_config",
}


@pytest.mark.parametrize("name", EXPORTS)
def test_public_exports_are_preserved(name):
    mod = importlib.import_module(name)
    expected = set(EXPORTS[name].split())
    assert expected <= set(mod.__all__)
    assert all(hasattr(mod, key) for key in expected)


SIGNATURES = [
    (B.MinimalSplineBasis, "(nodes, generating, check=True, *, order=None)"),
    (B.MinimalSplineBasis.sparse, "(self, t, deriv=0)"),
    (B.MinimalSplineBasis.dense, "(self, t, deriv=0)"),
    (B.MinimalSplineBasis.eval_sparse, "(self, t, deriv=0)"),
    (N.EdgeSpec, "(generating, nodes=None, param='coef', qi_kind='theta', n=8, a=-1.0, b=1.0, check=True)"),
    (N.KANLayer, "(n_in, n_out, edges, *, base=None, base_clamp=True, base_init='xavier', init=None, basis_cache=None)"),
    (N.KAN, "(widths, edges, *, base=None, base_clamp=True, base_init='xavier', init=None, share_basis=False)"),
    (N.KANLayer.derivative, "(self, z, deriv=1, outside='boundary')"),
    (N.KANLayer.edge_function, "(self, q, p, t, deriv=0, *, include_base=True)"),
    (N.KANLayer.lam_matrix, "(self, q, p)"),
    (N.KANLinear.refine, "(self, new_grid_size, n_sample=None)"),
    (N.KANLinear.regularization_loss, "(self, regularize_activation=1.0, regularize_entropy=1.0)"),
    (F.fit_edge, "(basis_like, t, y, weights=None, rcond=1e-13)"),
    (F.solve_linear_ode, "(basis_like, coeffs_fn, f_fn, colloc, bc_rows, w_bc=10.0, rcond=1e-13, tau=1e-08)"),
    (F.make_qi, "(kind, basis, strict=True)"),
    (F.refine, "(basis, coef, new_grid, return_basis=False)"),
]


@pytest.mark.parametrize("fn,expected", SIGNATURES, ids=[fn.__qualname__ for fn, _ in SIGNATURES])
def test_core_call_signatures(fn, expected):
    sig = inspect.signature(fn)
    sig = sig.replace(parameters=[p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()],
                      return_annotation=inspect.Signature.empty)
    assert str(sig) == expected


@pytest.mark.parametrize("param,cols", [("coef", 6), ("nodal", 9)])
def test_checkpoint_schema_and_strict_roundtrip(param, cols):
    def make():
        return N.KANLayer(2, 1, N.EdgeSpec(B.LocalTrig(1.2, trainable=True), n=4, param=param), base="silu")
    model = make()
    model.reset_parameters(torch.Generator().manual_seed(13))
    state = model.state_dict()
    expected = {"w_base": (1, 2), "_q0": (2,), "_c0": (2,), "_lo": (2,), "_hi": (2,),
                "_topology": (1, 2, 3), "_generator_aliases_v1": (1,),
                "_lam0": (0,) if param == "coef" else (6, 9), "_tau0": (0,) if param == "coef" else (9,),
                "bases.0.x": (5,), "bases.0.x_ext": (7,), "bases.0.gen.gamma": (), "params.0": (2, cols)}
    assert {key: tuple(v.shape) for key, v in state.items()} == expected
    restored = make()
    restored.load_state_dict(state, strict=True)
    x = torch.tensor([[-.5, .25], [.75, -.125]], dtype=torch.float64)
    torch.testing.assert_close(restored(x), model(x), rtol=1e-12, atol=1e-12)


def test_config_and_raw_record_contract():
    cfg = config_from_dict(dict(name="contract", task="regression", task_params=dict(n_train=8, n_test=10),
                               methods=[dict(name="mlp", params=dict(hidden=[3]))], targets=["f_T"],
                               seeds=dict(data=1, init=[2]), budget=dict(steps=1, check_every=1),
                               stop=dict(metric="train"), metrics=["rmse_test"]))
    data = cfg.to_dict()
    assert config_from_dict(json.loads(json.dumps(data))).to_dict() == data
    cell, seed = next(get_task(cfg).jobs())
    rec = run_job(data, None, cell, seed)
    assert rec["status"] == "ok"
    assert rec["cell"] == "mlp|f_T" and rec["seed"] == 2
    assert rec["job_hash"] == "bc48e9895814"
    keys = "experiment cell factors seed method method_name method_params target job_hash status metrics timing train versions utc"
    assert set(keys.split()) <= rec.keys()
    assert set(rec["metrics"]) == {"rmse_test"}
    assert json.loads(json.dumps(rec))["job_hash"] == rec["job_hash"]
