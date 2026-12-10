"""Budget and stopping contracts for the two shared training loops."""
import pytest
import torch

from minimal_kan_bench.training import TrainingError, train

DT = torch.float64


def data():
    x = torch.ones(8, 1, dtype=DT)
    return {"x_tr": x, "y_tr": x, "x_val": x, "y_val": 3*x,
            "x_te": x, "y_te": 5*x}


def model():
    m = torch.nn.Linear(1, 1, bias=False, dtype=DT)
    with torch.no_grad():
        m.weight.fill_(1.)
    return m


@pytest.mark.parametrize("split,target", [("train", 1.), ("val", 3.), ("test", 5.)])
def test_every_step_stops_on_requested_split(split, target):
    d = data()
    m = model()
    with torch.no_grad():
        m.weight.fill_(target)
    r = train(m, d, init="none", steps=4, report_point="every_step",
              stop_metric=split, stop_tol=0., legacy_stop_on_test=split == "test")
    assert r["epochs_done"] == 0
    assert r["best_epoch"] == 0
    assert m.weight.item() == target


def test_every_step_does_not_stop_on_exact_training_fit_if_validation_is_wrong():
    r = train(model(), data(), init="none", steps=3, report_point="every_step",
              stop_metric="val", stop_tol=0.)
    assert r["epochs_done"] == 3


def test_every_step_requires_requested_stop_data():
    d = data()
    del d["x_val"], d["y_val"]
    with pytest.raises(TrainingError, match="stop_metric"):
        train(model(), d, init="none", steps=1, report_point="every_step", stop_tol=.1)


@pytest.mark.parametrize("kwargs", [dict(batch_size=2), dict(extend_to=4), dict(tols=[.1]),
                                    dict(time_s=.1), dict(checkpoints=[4])])
def test_every_step_rejects_unsupported_or_over_budget_options(kwargs):
    with pytest.raises(TrainingError, match="every_step"):
        train(model(), data(), init="none", steps=3, report_point="every_step", **kwargs)


def test_lbfgs_does_not_silently_ignore_batch_size():
    with pytest.raises(TrainingError, match="batch_size"):
        train(model(), data(), init="none", steps=1, optimizer="lbfgs", batch_size=2, batch_seed=17)


def test_minibatch_seed_defaults_to_init_seed():
    d = data()
    a, b = model(), model()
    d["y_tr"] = torch.linspace(0, 2, 8, dtype=DT)[:, None]
    for m, kw in [(a, {}), (b, {"batch_seed": 17})]:
        train(m, d, init="none", seed=17, steps=2, batch_size=2, **kw)
    assert torch.equal(a.weight, b.weight)


@pytest.mark.parametrize("size", [0, -2])
def test_invalid_batch_size_fails_before_training(size):
    with pytest.raises(TrainingError, match="batch_size must be positive"):
        train(model(), data(), init="none", steps=1, batch_size=size, batch_seed=17)
