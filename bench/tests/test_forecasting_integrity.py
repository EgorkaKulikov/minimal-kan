"""Forecasting runs must have valid final metrics and comparable evaluation windows."""
import math
from types import SimpleNamespace

import pytest
import torch

from minimal_kan_bench.suites.forecasting_e import _external as X, _t11analysis as A
from minimal_kan_bench.suites.forecasting_e.model import CalendarKAN


@pytest.mark.parametrize('mse,mae', [('nan', '0.2'), ('inf', '0.2'), ('0.3', 'nan'),
                                    ('-1', '0.2'), ('0.3', 'inf')])
def test_final_invalid_metrics_are_not_replaced_by_earlier_valid_metrics(mse, mae):
    parsed = X.parse_log(f'test 2785\nmse:0.3, mae:0.2\nmse:{mse}, mae:{mae}\n')
    assert not A.ok(dict(parsed, returncode=0))
    assert parsed['nan']


@pytest.mark.parametrize('value', ['nan', 'inf', '-inf', '-1'])
def test_invalid_validation_loss_is_detected(value):
    parsed = X.parse_log(f'Vali Loss: 0.1\nVali Loss: {value}\nmse:0.3, mae:0.2\n')
    assert parsed['nan']
    assert not A.ok(dict(parsed, returncode=0))


def valid_rows():
    return [dict(dataset=d, horizon=h, method=m, seed=s, lradj='type1' if schedule == 'type1' else 'cosine',
                 epochs=10 if schedule == 'type1' else 20, returncode=0, mse=.3, mae=.2, nan=False,
                 n_test=(2880 if d == 'ETTh1' else 11520)-h+1, params=100)
            for schedule, d, h, m in A.required_keys() for s in A.FULL_SEEDS]


@pytest.mark.parametrize('key,value', [('mse', math.nan), ('mae', math.inf), ('mae', None),
                                     ('mse', -1.), ('n_test', None), ('n_test', 2784), ('params', 101)])
def test_bad_or_incomparable_run_blocks_complete_analysis(key, value):
    rows = valid_rows()
    rows[0][key] = value
    assert A.completeness(rows)


def test_consistently_wrong_window_counts_are_rejected():
    rows = valid_rows()
    for r in rows:
        if r['dataset'] == 'ETTh1' and r['horizon'] == 192:
            r['n_test'] -= 1
    assert A.completeness(rows)


def test_complete_comparable_rows_are_accepted():
    assert A.completeness(valid_rows()) == []


def test_external_run_with_invalid_metrics_is_retryable(tmp_path, monkeypatch):
    monkeypatch.setattr(X, 'check_checkout', lambda *args: None)
    monkeypatch.setattr(X, 'scratch_tree', lambda *args, **kw: str(tmp_path))
    monkeypatch.setattr(X.subprocess, 'run', lambda *args, **kw: SimpleNamespace(
        returncode=0, stdout='test 2785\nmse:nan, mae:0.2\n', stderr=''))
    with pytest.raises(RuntimeError, match='invalid forecasting metrics'):
        X.run_one(str(tmp_path), 'ETTh1', 96, 'A', 1)


@pytest.mark.parametrize('c_mse,expected_c,wording_c', [
    pytest.param([.15]*8, (0, 8, 8, .5),
                 'A vs C: lower median MSE in 0 of 8 cells for A, 8 for C; 0 ties.', id='unanimity'),
    pytest.param([.6]*2 + [.15]*4 + [.3]*2, (2, 4, 8, .75),
                 'A vs C: lower median MSE in 2 of 8 cells for A, 4 for C; 2 ties.', id='mixed'),
    pytest.param([.3]*8, (0, 0, 8, 1.0),
                 'A vs C: lower median MSE in 0 of 8 cells for A, 0 for C; 8 ties.', id='ties'),
])
def test_comparison_reports_directions_descriptively(c_mse, expected_c, wording_c):
    mse_by_cell = dict(zip(A.CELLS, c_mse, strict=True))
    rows = valid_rows()
    for r in rows:
        if r['method'] == 'C':
            r['mse'] = mse_by_cell[r['dataset'], r['horizon']]
    res, _ = A.full(rows)
    for summary, expected in [(res['A_vs_B'], (0, 0, 8, 1.0)),
                              (res['A_vs_C'], expected_c)]:
        assert tuple(summary[k] for k in ('pos', 'neg', 'n', 'median_r')) == expected
        assert all(summary[k] is None for k in ('outcome', 'p', 'ci', 'ci_cov'))
    assert wording_c in res['wording_primary']


@pytest.mark.parametrize('arm', ['A', 'B', 'C', 'D'])
def test_calendar_forecast_does_not_use_decoder_values_or_other_marks(arm):
    m = CalendarKAN(4, 3, 'h', arm, 2, lag_n=3, cal_n=5)
    g = torch.Generator().manual_seed(4)
    x = torch.rand(2, 4, 2, generator=g, dtype=torch.float64)
    marks = torch.rand(2, 5, 4, generator=g, dtype=torch.float64)-.5
    with torch.no_grad():
        y = m(x, None, None, marks)
        changed = torch.full_like(marks, float('nan'))
        changed[:, 2] = marks[:, 2]
        torch.testing.assert_close(m(x, torch.full_like(x, float('nan')), torch.full_like(x, float('nan')), changed), y)
        for c in range(2):
            torch.testing.assert_close(m(x[:, :, c:c+1], None, None, marks), y[:, :, c:c+1])
