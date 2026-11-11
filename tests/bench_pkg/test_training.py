"""The single training loop reproduces the former loops exactly (same parameters)."""
import pytest
import torch

from minimal_kan.bench.grant_bench import train as GBT
from minimal_kan_bench.tasks.regression import make_data
from minimal_kan_bench.targets import get_target
from minimal_kan_bench.training import TrainingError, train

from ._legacy import load

G = load("gk_harness")
GT = load("gk_targets")
KEYS = ("epochs_to", "epochs_to_ext", "stopped_at", "best_epoch", "rmse_test", "rmse_train",
        "rmse_test_final", "rmse_train_final", "diverged", "best_upto")


@pytest.mark.parametrize("variant, target, stop_tol", [("T", "f_T", 1e-12), ("B", "runge", 1e-12),
                                                      ("cheb", "f_H", None), ("H", "f_H", 0.05)])
def test_checkpoint_mode_equals_gk_harness_train_tol(variant, target, stop_tol):
    data = G.make_data(GT.get_target(target), 200, 300)
    d2 = make_data(get_target(target), 20261001, 200, 300)
    assert all(torch.equal(a, b) for a, b in zip(data, (d2["x_tr"], d2["y_tr"], d2["x_te"], d2["y_te"])))
    m1, m2 = G.build_model(variant, [1, 1], 6), G.build_model(variant, [1, 1], 6)
    r1 = G.train_tol(m1, data, seed=3, cap=200, extend_to=260, check_every=20, tols=(1e-2, 1e-12),
                     stop_tol=stop_tol, metric="test", slices=(60,))
    r2 = train(m2, d2, seed=3, steps=200, extend_to=260, check_every=20, tols=(1e-2, 1e-12),
               stop_metric="test", stop_tol=stop_tol, legacy_stop_on_test=True, checkpoints=(60,))
    for k in KEYS:
        assert r1[k] == r2[k], k
    assert r1["rmse_test_at_cap"] == r2["rmse_stop_at_cap"]
    assert r1["curve"] == [tuple(c) for c in r2["curve"]]
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))


def test_checkpoint_mode_train_metric_equals_gk_harness():
    data = G.make_data(GT.get_target("f_ET"), 150, 200)
    d2 = make_data(get_target("f_ET"), 20261001, 150, 200)
    m1, m2 = G.build_model("ET", [1, 1], 5), G.build_model("ET", [1, 1], 5)
    r1 = G.train_tol(m1, data, seed=1, cap=120, check_every=10, tols=(1e-3,), stop_tol=None,
                     metric="train")
    r2 = train(m2, d2, seed=1, steps=120, check_every=10, tols=(1e-3,), stop_metric="train")
    for k in ("epochs_to", "stopped_at", "best_epoch", "rmse_test", "rmse_train"):
        assert r1[k] == r2[k], k


def test_every_step_mode_equals_grant_bench_run_job(monkeypatch):
    torch.set_default_dtype(torch.float64)
    job = {"method": "mlp", "cfg": {"act": "silu", "depth": 1}, "target": "a1", "P": 40, "seed": 2,
           "epochs": [30, 60], "lr": 1e-2, "phase": "refit"}
    rec = GBT.run_job(dict(job))
    if rec.get("status") != "ok":
        pytest.skip(f"grant_bench job not runnable here: {rec.get('status')} {rec.get('error')}")
    from minimal_kan.bench.grant_bench import methods
    data = GBT.make_data("a1")
    d = {"x_tr": data["x_all"], "y_tr": data["y_all"], "x_val": data["x_val"],
         "y_val": data["y_val"], "x_te": data["x_te"], "y_te": data["y_te"]}
    torch.manual_seed(2)
    model = methods.build(job["method"], job["cfg"], [1, 1], rec["size"])
    r = train(model, d, seed=2, init="none", steps=60, checkpoints=(30, 60), stop_tol=1e-12,
              report_point="every_step")
    for k in (30, 60):
        for s in ("train", "val", "test"):
            assert r[f"rmse_{s}_{k}"] == rec[f"rmse_{s}_{k}"], (s, k)
        assert r[f"best_epoch_{k}"] == rec[f"best_epoch_{k}"]
    assert r["rmse_train_final"] == rec["rmse_train_final"] and r["diverged"] == rec["diverged"]


def test_stop_on_test_refused_and_val_default():
    d = make_data(get_target("f_T"), 1, 50, 50, n_val=20)
    from minimal_kan_bench.methods import build_method
    m = build_method("minimal-kan", [1, 1], {"family": "B", "n": 4})
    with pytest.raises(TrainingError, match="TEST"):
        train(m, d, seed=1, steps=5, stop_metric="test", stop_tol=1e-3)
    r = train(m, d, seed=1, steps=20, check_every=5, stop_tol=1e9)
    assert r["stop_metric"] == "val" and r["stopped_at"] == 5
