"""The single training loop reproduces the former loops exactly (same parameters).

The former side (experiments/paper-ml/common gk_harness.train_tol / make_data / build_model and
grant_bench.train.run_job) is a golden fixture (bench/tests/data/golden/training.*) produced with
exactly these cases: the records, the final state dicts and the data.
"""
import pytest
import torch

from minimal_kan import baselines as NB
from minimal_kan_bench.suites.synthetic_tml import model_for
from minimal_kan_bench.tasks.regression import make_data
from minimal_kan_bench.targets import get_target
from minimal_kan_bench.training import TrainingError, train

from ._golden import load, nan_eq

A, V = load("training")
KEYS = ("epochs_to", "epochs_to_ext", "stopped_at", "best_epoch", "rmse_test", "rmse_train",
        "rmse_test_final", "rmse_train_final", "diverged", "best_upto")


@pytest.mark.parametrize("variant, target, stop_tol", [("T", "f_T", 1e-12), ("B", "runge", 1e-12),
                                                      ("cheb", "f_H", None), ("H", "f_H", 0.05)])
def test_checkpoint_mode_equals_gk_harness_train_tol(variant, target, stop_tol):
    k = f"tol/{variant}/{target}/{stop_tol}"
    old = V[k]
    d2 = make_data(get_target(target), 20261001, 200, 300)
    assert all(torch.equal(A[f"{k}/data{i}"], d2[n]) for i, n in enumerate(("x_tr", "y_tr", "x_te", "y_te")))
    m2 = model_for(variant, [1, 1], 6)
    r2 = train(m2, d2, seed=3, steps=200, extend_to=260, check_every=20, tols=(1e-2, 1e-12),
               stop_metric="test", stop_tol=stop_tol, legacy_stop_on_test=True, checkpoints=(60,))
    for kk in KEYS:
        assert nan_eq(r2[kk], old[kk]), kk
    assert nan_eq(r2["rmse_stop_at_cap"], old["rmse_test_at_cap"])
    assert nan_eq([list(c) for c in r2["curve"]], old["curve"])
    names = V[k + "/state_names"]
    # The historical fixture predates these structural checkpoint buffers.
    metadata = {"_generator_aliases_v1", "_residual_aliases_v1",
                "layers.0._generator_aliases_v1", "layers.0._topology"}
    state = {n: v for n, v in m2.state_dict().items() if n in names or n not in metadata}
    assert set(state) == set(names)
    assert all(torch.equal(state[n], A[f"{k}/state/{n}"]) for n in names)


def test_checkpoint_mode_train_metric_equals_gk_harness():
    d2 = make_data(get_target("f_ET"), 20261001, 150, 200)
    m2 = model_for("ET", [1, 1], 5)
    r2 = train(m2, d2, seed=1, steps=120, check_every=10, tols=(1e-3,), stop_metric="train")
    for k in ("epochs_to", "stopped_at", "best_epoch", "rmse_test", "rmse_train"):
        assert nan_eq(r2[k], V["train_metric"][k]), k


def test_every_step_mode_equals_grant_bench_run_job():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        rec = V["run_job/record"]
        assert rec["status"] == "ok"
        d = {"x_tr": A["run_job/data/x_all"], "y_tr": A["run_job/data/y_all"], "x_val": A["run_job/data/x_val"],
             "y_val": A["run_job/data/y_val"], "x_te": A["run_job/data/x_te"], "y_te": A["run_job/data/y_te"]}
        torch.manual_seed(2)
        model = NB.MLP([1] + [rec["size"]] * rec["cfg"]["depth"] + [1], rec["cfg"]["act"])   # former methods.build
        r = train(model, d, seed=2, init="none", steps=60, checkpoints=(30, 60), stop_tol=1e-12,
                  report_point="every_step")
        for k in (30, 60):
            for s in ("train", "val", "test"):
                assert r[f"rmse_{s}_{k}"] == rec[f"rmse_{s}_{k}"], (s, k)
            assert r[f"best_epoch_{k}"] == rec[f"best_epoch_{k}"]
        assert r["rmse_train_final"] == rec["rmse_train_final"] and r["diverged"] == rec["diverged"]
    finally:
        torch.set_default_dtype(prev)


def test_stop_on_test_refused_and_val_default():
    d = make_data(get_target("f_T"), 1, 50, 50, n_val=20)
    from minimal_kan_bench.methods import build_method
    m = build_method("minimal-kan", [1, 1], {"family": "B", "n": 4})
    with pytest.raises(TrainingError, match="TEST"):
        train(m, d, seed=1, steps=5, stop_metric="test", stop_tol=1e-3)
    r = train(m, d, seed=1, steps=20, check_every=5, stop_tol=1e9)
    assert r["stop_metric"] == "val" and r["stopped_at"] == 5
