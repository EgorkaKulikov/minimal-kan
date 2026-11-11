"""TSLib model module for the bench port of T-ML-11 (copied into a scratch TSLib tree by the suite).

The pinned TSLib checkout with the T-ML-11 patches has ``models/CalendarKAN.py`` importing the former
``calendar_kan`` (core).  The suite runs TSLib from a scratch copy in which this file replaces that module,
so the arms use ``minimal_kan_bench.suites.forecasting_e.model.CalendarKAN`` (minimal_kan.nn); the run.py
arguments come from ``tslib-calendar-kan.patch`` unchanged.
"""
from minimal_kan_bench.suites.forecasting_e.model import CalendarKAN


class Model(CalendarKAN):
    def __init__(self, configs):
        super().__init__(seq_len=configs.seq_len, pred_len=configs.pred_len, freq=configs.freq,
                         arm=configs.kan_arm, label_len=configs.label_len, lag_n=configs.kan_lag_n,
                         lag_a=configs.kan_lag_a, lag_b=configs.kan_lag_b, cal_n=configs.kan_cal_n)

    def float(self):  # keep the float64 basis and coefficients
        return self
