"""Regression contracts for sample-wise metrics and training losses."""
import pytest
import torch

from minimal_kan_bench.metrics import max_abs, predict, rmse
from minimal_kan_bench.training import train

DT = torch.float64


@pytest.mark.parametrize('column_output,column_target', [(False, True), (True, False), (True, True), (False, False)])
def test_scalar_column_alignment_never_broadcasts_samples(column_output, column_target):
    x = torch.tensor([1., 2., 3.], dtype=DT)
    model = torch.nn.Identity()
    y = x[:, None] if column_target else x
    inp = x[:, None] if column_output else x
    assert predict(model, inp, y).shape == y.shape
    assert rmse(model, inp, y) == 0
    assert max_abs(model, inp, y) == 0


@pytest.mark.parametrize('shape', [(1, 2), (3, 1), (2,), ()])
def test_incompatible_predictions_fail_instead_of_broadcasting(shape):
    x = torch.zeros(shape, dtype=DT)
    y = torch.zeros((3, 2), dtype=DT)
    for fn in (predict, rmse, max_abs):
        with pytest.raises(ValueError, match='prediction shape'):
            fn(torch.nn.Identity(), x, y)


@pytest.mark.parametrize('column_target', [False, True])
def test_training_uses_same_sample_alignment_as_metrics(column_target):
    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones((), dtype=DT))

        def forward(self, x):
            return self.w*x

    x = torch.tensor([1., 2., 3.], dtype=DT)
    y = x[:, None] if column_target else x
    model = Scale()
    result = train(model, {'x_tr': x, 'y_tr': y}, init='none', steps=1,
                   check_every=1, stop_metric='train')
    assert result['rmse_train'] == 0
    assert model.w.item() == 1
